// Single-threaded, CPU-only 128x128 static-scene view synthesis.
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
    V pyramid[21824], bg[W];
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
        V* prev=pyramid;
        for(int w=W;w>8;w/=2){
            V* cur=prev+w*w;
            for(int j=0;j<w;j+=2) for(int i=0;i<w;i+=2) {
                auto p=prev+j*w+i;
                cur[(j/2)*(w/2)+i/2]=(p[0]+p[1]+p[w]+p[w+1])*.25f;
            }
            prev=cur;
        }
    }
};
struct View {
    float a[3][3],f,g,c,d,t[3],strength;
    int mip,step;
    float floor_x, floor_y, floor_z; bool outdoor;
    View(const double* start,const double* now,const double* k0,const double* k,bool metric) {
        f=k0[0]; g=k0[4]; c=k0[2]-.5; d=k0[5]-.5;
        float r[3][3]={}, b[3]={};
        for(int i=0;i<3;i++) for(int m=0;m<3;m++) {
            for(int j=0;j<3;j++) r[i][j]+=start[4*m+i]*now[4*m+j];
            b[i]+=start[4*m+i]*(now[m*4+3]-start[m*4+3]);
        }
        float angle=std::acos(std::clamp((r[0][0]+r[1][1]+r[2][2]-1.f)*.5f,-1.f,1.f));
        outdoor=metric;
        // Z-up simulated scene. Intersect the ground or a distant wall.
        float height=std::max(.4f,1.6f+float(now[11]-start[11]));
        floor_x=-now[8]/k[0]/height;
        floor_y=-now[9]/k[4]/height;
        floor_z=-now[10]/height-floor_x*(k[2]-.5f)-floor_y*(k[5]-.5f);
        float rho=metric? 1.f:1.15f;
        for(int i=0;i<3;i++){
            t[i]=b[i]*rho;
            a[i][0]=r[i][0]/k[0];
            a[i][1]=r[i][1]/k[4];
            a[i][2]=r[i][2]-a[i][0]*(k[2]-.5)-a[i][1]*(k[5]-.5);
        }
        float dx=t[0]*f, dy=t[1]*g, dz=t[2]*53;
        float parallax=std::sqrt(dx*dx+dy*dy+dz*dz)*(metric?.071f:1.f);
        float uncertainty=parallax*(metric?.37f:.30f)+angle*(metric?.68f:2.5f);
        strength=1.f/std::sqrt(1+uncertainty*uncertainty*.012f+angle*angle*.19f);
        mip=uncertainty<.75f?0:uncertainty<1.5f?1:uncertainty<3.f?2:uncertainty<6.f?3:4;
        step=uncertainty<.35f?1:mip<=1?2:4;
    }
};
inline void pixel(U* p, V f){
    p[0]=U(f[0]+.5f);p[1]=U(f[1]+.5f);p[2]=U(f[2]+.5f);
}
template<int S> void draw(const Scene& s,const View& v,U* dst){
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
            if(z<=.001f || (!v.outdoor && v.t[2]>=1)){ line[i]=bg;continue;}
            float u,b;
            if(v.outdoor) {
                float inv=std::max(.04f,v.floor_x*x+v.floor_y*y+v.floor_z);
                float iz=z+v.t[2]*inv;
                if(iz<=.001f){ line[i]=bg; continue; }
                u=v.f*((ox+a[0][0]*x)+v.t[0]*inv)/iz+v.c;
                b=v.g*((oy+a[1][0]*x)+v.t[1]*inv)/iz+v.d;
            } else {
                float q=(1-v.t[2])/z;
                u=v.f*(v.t[0]+(ox+a[0][0]*x)*q)+v.c;
                b=v.g*(v.t[1]+(oy+a[1][0]*x)*q)+v.d;
            }
            float edge=64-std::max(std::abs(u-63.5f),std::abs(b-63.5f));
            if(edge<=0){line[i]=bg;continue;}
            V val=get(src,w,(u+.5f)*scale-.5f,(b+.5f)*scale-.5f);
            line[i]=mix(bg,val,v.strength*sat(edge*(.9f/S)));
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
extern "C" void rapid(const U* image,const double* cam,const double* k,int frames,U* result) {
    auto ptr=std::make_unique<Scene>(image);
    Scene& scene=*ptr;
    bool metric=false;
    for(int i=0;i<16;i++) if(std::abs(cam[i]-(i%5==0?1.:0.))>.1) metric=true;
    for(int i=0;i<frames;i++,result+=N*3){
        const double* now=cam+16*i;
        bool match=true;
        for(int j=0;j<16;j++) if(std::abs(now[j]-cam[j])>1e-5) match=false;
        for(int j=0;j<9;j++) if(std::abs(k[9*i+j]-k[j])>1e-5) match=false;
        if(match){ std::memcpy(result,image,N*3);continue; }
        View view(cam,now,k,k+9*i,metric);
        if(view.step==1) draw<1>(scene,view,result);
        else if(view.step==2) draw<2>(scene,view,result);
        else draw<4>(scene,view,result);
    }
}
