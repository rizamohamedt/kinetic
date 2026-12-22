#pragma once
#include <atomic>
#include <thread>
#include <algorithm>

// A fixed cap includes the calling thread. Each index owns its full destination.
// All workers share one read-only reference image and camera path per call.
template<class Function>
void render_frames(int frames, int requested, const Function& fn) {
    int n=std::min(frames,std::clamp(requested,1,6));
    if(n<2) {
        for(int i=0;i<frames;++i) fn(i);
        return;
    }
    std::atomic<int> next(0);
    auto worker=[&](){
        while(true) {
            const int i=next.fetch_add(1,std::memory_order_relaxed);
            if(i>=frames)break;
            fn(i);
        }
    };
    std::thread pool[5];
    int created=0;
    try{
        for(; created<n-1; ++created)pool[created]=std::thread(worker);
    }catch(const std::system_error&){ /* Any remaining frames run on caller. */ }
    worker();
    for(int i=0;i<created;++i)pool[i].join();
}
