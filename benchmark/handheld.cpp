#include "workers.h"
// CPU-only 128x128 handheld scene reprojection.
// Compile with clang++ or g++ using -O3 -std=c++17 -fPIC -shared.
// Four float lanes carry BGR and confidence, never four future frames.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>

namespace {
using V = float __attribute__((vector_size(16)));
using U = uint8_t;
constexpr int W=128, N=W*W;
inline float sat(float f) { return std::min(1.f, std::max(0.f,f)); }
inline V mix(V a, V b, float u) {return a + (b-a)*u;}
inline V get(const V* p,int w,float x,float y) {
    x=std::clamp(x,0.f,w-1.0001f);
    y=std::clamp(y,0.f,w-1.0001f);
    int i=int(x), j=int(y);
    p+=j*w+i;
    return mix(mix(p[0],p[1],x-i), mix(p[w],p[w+1],x-i),y-j);
}
struct Scene {
    // Levels 0..4. The original pixels are copied once.
    V pyramid[21824], bg[W], far[8*8], average{};
    Scene(const U* image) {
        V rows[W]={}, mean={};
        for(int i=0;i<N;i++){
            V f={float(image[3*i]),float(image[3*i+1]),float(image[3*i+2]),0};
            pyramid[i]=f;
            rows[i/W]+=f*(1.f/W);
        }
        for(auto v: rows) mean+=v*(1.f/W);
        for(int y=0;y<W;y++){
            V h={};
            for(int j=-14;j<=14;j++) h+=rows[std::clamp(y+j,0,W-1)]*((15.f-std::abs(j))/225.f);
            bg[y]=mix(h,mean,.32f);
        }
        average=mean;
        V* prev=pyramid;
        for(int w=W;w>8;w/=2){
            V* cur=prev+w*w;
            for(int j=0;j<w;j+=2) for(int i=0;i<w;i+=2) {
                auto p=prev+j*w+i;
                cur[(j/2)*(w/2)+i/2]=(p[0]+p[1]+p[w]+p[w+1])*.25f;
            }
            prev=cur;
        }
        for(int y=0;y<8;y++) for(int x=0;x<8;x++){
            V c={};
            for(int j=-1;j<=1;j++) for(int i=-1;i<=1;i++)
                c+=prev[std::clamp(y+j,0,7)*8+std::clamp(x+i,0,7)]*float((j==0?2:1)*(i==0?2:1))/16.f;
            far[y*8+x]=mix(bg[y*16+8],c,.38f);
        }
    }
};
struct View {
    float a[3][3],fx,fy,cx,cy,dx,dy,dz,weight,sigma,nearWeight,desaturate;
    int mip,step;
    View(const double* start,const double* now,const double* k0,const double* k) {
        fx=k0[0]; fy=k0[4]; cx=k0[2]-.5; cy=k0[5]-.5;
        float r[3][3]={}, b[3]={};
        for(int i=0;i<3;i++) for(int m=0;m<3;m++) {
            for(int j=0;j<3;j++) r[i][j]+=start[4*m+i]*now[4*m+j];
            b[i]+=start[4*m+i]*(now[m*4+3]-start[m*4+3]);
        }
        float angle=std::acos(std::clamp((r[0][0]+r[1][1]+r[2][2]-1.f)*.5f,-1.f,1.f));
        for(int i=0;i<3;i++){
            a[i][0]=r[i][0]/k[0];a[i][1]=r[i][1]/k[4];
            a[i][2]=r[i][2]-a[i][0]*(k[2]-.5)-a[i][1]*(k[5]-.5);
        }
        dx=b[0]*fx;dy=b[1]*fy;dz=b[2];
        float d2=dx*dx+dy*dy+dz*dz*2731;
        sigma=std::sqrt(d2/36+4*angle*angle);
        weight=1/std::sqrt(1+d2/576+angle*angle*.64f);
        // Extend neighboring colors into narrow areas revealed by small motions.
        const float u=angle/.22f,v=d2/1024.f;
        nearWeight=1.f/(1+u*u*u*u+v*v);
        desaturate=.4f*sat((sigma-.75f)*.5f);
        mip=sigma<.58f?0:sigma<1.35f?1:sigma<2.65f?2:sigma<5.2f?3:4;
        step=sigma<1.05f?1:sigma<3.7f?2:4;
    }
};
inline void pixel(U* p, V f){
    p[0]=U(f[0]+.5f);p[1]=U(f[1]+.5f);p[2]=U(f[2]+.5f);
}
template<int S,bool Refine> void draw(const Scene& s,const View& v,U* dst){
    constexpr int L=W/S;
    V rows[2][L+1];
    auto w=W; const V* src=s.pyramid;
    for(int i=0;i<v.mip;i++){src+=w*w;w/=2;}
    float scale=float(w)/W;
    auto& a=v.a;
    for(int j=0;j<=L;j++){
        V* line=rows[j%2];
        int y=std::min(W-1,j*S);
        V bg=s.bg[y];
        float ox=a[0][1]*y+a[0][2],oy=a[1][1]*y+a[1][2],oz=a[2][1]*y+a[2][2];
        for(int i=0;i<=L;i++){
            float x=std::min(W-1,i*S);
            float z=oz+a[2][0]*x;
            if(z<=.001f){line[i]=Refine?s.average:bg;continue;}
            float u=v.fx*(ox+a[0][0]*x)/z;
            float b=v.fy*(oy+a[1][0]*x)/z;
            float du=v.dx-v.dz*u, db=v.dy-v.dz*b;
            u+=v.cx;b+=v.cy;
            V color={};
            float alpha=0;
            // Frontoparallel planes evenly spaced in inverse depth. The
            // intersection's source coordinates are affine in that quantity.
            constexpr float weights[]={.25f,.5f,.25f};
            for(int j=0;j<3;j++){
                const float rho=.4f+.6f*j;
                if(rho*v.dz>=1)continue;
                float px=u+du*rho, py=b+db*rho;
                float edge=64-std::max(std::abs(px-63.5f),std::abs(py-63.5f));
                if(edge<=0)continue;
                float wj=weights[j]*sat((edge+.5f)/(1+1.5f*v.sigma));
                color+=get(src,w,(px+.5f)*scale-.5f,(py+.5f)*scale-.5f)*wj;
                alpha+=wj;
            }
            if constexpr(Refine){
                V fill=s.average;
                if (alpha*v.weight<.9999f) {
                    fill=get(s.far,8,(u+.5f)*.0625f-.5f,(b+.5f)*.0625f-.5f);
                    if (v.nearWeight>.005f) {
                        // A 32-pixel mip approximates the locally smoothed edge.
                        V near=get(s.pyramid+N+N/4,32,(u+du+.5f)*.25f-.5f,(b+db+.5f)*.25f-.5f);
                        fill=mix(fill,near,v.nearWeight);
                    }
                }
                line[i]=mix(fill+(color-fill*alpha)*v.weight,s.average,v.desaturate);
            } else line[i]=bg+(color-bg*alpha)*v.weight;
        }
        if(!j) continue;
        V* prev=rows[1-j%2];
        for(int dj=0;dj<S;dj++) {
            float vfrac=float(dj)/S;
            V left=mix(prev[0],line[0],vfrac);
            for(int i=0;i<L;i++){
                V right=mix(prev[i+1],line[i+1],vfrac);
                for(int di=0;di<S;di++){
                    pixel(dst,mix(left,right,float(di)/S));
                    dst+=3;
                }
                left=right;
            }
        }
    }
}
}
template<bool Refine> void process(const U* image,const double* cam,const double* k,int frames,U* base,int workers) {
    auto ptr=std::make_unique<Scene>(image);
    Scene& scene=*ptr;
    render_frames(frames,workers,[&](int i){
        U* result=base+size_t(i)*N*3;
        const double* now=cam+16*i;
        bool match=true;
        for(int j=0;j<16;j++) if(std::abs(now[j]-cam[j])>1e-5) match=false;
        for(int j=0;j<9;j++) if(std::abs(k[9*i+j]-k[j])>1e-5) match=false;
        if(match){ std::memcpy(result,image,N*3);return; }
        View view(cam,now,k,k+9*i);
        if(view.step==1) draw<1,Refine>(scene,view,result);
        else if(view.step==2) draw<2,Refine>(scene,view,result);
        else draw<4,Refine>(scene,view,result);
    });
}

extern "C" void handheld(const U* image,const double* cam,const double* k,int frames,U* base,int workers) {
    process<false>(image,cam,k,frames,base,workers);
}
extern "C" void stabilized(const U* image,const double* cam,const double* k,int frames,U* base,int workers) {
    process<true>(image,cam,k,frames,base,workers);
}
