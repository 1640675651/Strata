// Host-only contract check. The fake backend runs graph-builder callbacks
// immediately and records native calls. It does not execute a device graph.
#include <chrono>
#include <cstdlib>
#include <future>
#include <iostream>
#include <limits>
#include <string>
#include <stdexcept>
#include <vector>

#define CHECK(expr) do { if (!(expr)) throw std::logic_error(#expr); } while (0)
namespace sycl {
enum class backend {ext_oneapi_level_zero, other};
namespace info::device {struct name{};}
struct device {
    std::string name;
    template<class> std::string get_info() const {return name;}
};
struct interop_handle {
    template<backend> int ext_codeplay_get_native_graph() {return 3;}
};
struct handler {
    template<class F> void ext_codeplay_enqueue_native_command(F f) {f(interop_handle{});}
};
struct queue {
    bool ordered=true;
    backend api=backend::ext_oneapi_level_zero;
    std::string model="Intel Arc A770";
    bool is_in_order() const {return ordered;}
    backend get_backend() const {return api;}
    device get_device() const {return {model};}
    int get_context() const {return 1;}
    template<class F> void submit(F f) {handler h; f(h);}
};
template<backend> int get_native(int c) {return c;}
template<backend> int get_native(device) {return 2;}
}

#ifdef STRATA_SYCL_A770_EVENTS
using ze_result_t=int;
using ze_event_pool_handle_t=int*;
using ze_event_handle_t=int*;
enum {ZE_RESULT_SUCCESS,ZE_RESULT_NOT_READY,ZE_STRUCTURE_TYPE_EVENT_POOL_DESC,
      ZE_STRUCTURE_TYPE_EVENT_DESC,ZE_EVENT_POOL_FLAG_HOST_VISIBLE,ZE_EVENT_SCOPE_FLAG_HOST,ERROR_RC};
struct ze_event_pool_desc_t {int type; void* next; int flags; unsigned count;};
struct ze_event_desc_t {int type; void* next; unsigned index; int signal, wait;};
struct Backend {
    int pool=0, live=0, fail_create=-1, fail_signal=-1, fail_reset=-1;
    int query=ZE_RESULT_SUCCESS, barrier=ZE_RESULT_SUCCESS;
    std::vector<int> commands, resets, signals, polls;
} fake;
std::promise<void> poll_entered, poll_release;

int zeEventPoolCreate(int context,ze_event_pool_desc_t* d,int n,int* dev,int** out) {
    CHECK(context==1 && n==1 && *dev==2 && d->flags==ZE_EVENT_POOL_FLAG_HOST_VISIBLE);
    CHECK(fake.pool==0);
    fake.pool=int(d->count); *out=&fake.pool; return 0;
}
int zeEventCreate(int* p,ze_event_desc_t* d,int** out) {
    CHECK(p==&fake.pool && int(d->index)<*p);
    CHECK(d->signal==ZE_EVENT_SCOPE_FLAG_HOST && d->wait==ZE_EVENT_SCOPE_FLAG_HOST);
    if (int(d->index)==fake.fail_create) return ERROR_RC;
    *out=new int(int(d->index)); ++fake.live; return 0;
}
int zeEventDestroy(int* h) {if(!fake.pool) std::abort(); delete h; --fake.live; return 0;}
int zeEventPoolDestroy(int*) {if(fake.live) std::abort(); fake.pool=0; return 0;}
int zeCommandListAppendBarrier(int list,int* signal,int n,int** wait) {
    CHECK(list==3 && (signal ? (!n && !wait) : (n==1 && wait)));
    fake.commands.push_back(signal ? *signal+1 : -(**wait+1));
    return fake.barrier;
}
int zeEventHostReset(int* h) {fake.resets.push_back(*h);return *h==fake.fail_reset?ERROR_RC:0;}
int zeEventHostSignal(int* h) {fake.signals.push_back(*h);return *h==fake.fail_signal?ERROR_RC:0;}
int zeEventQueryStatus(int* h) {
    if(fake.polls.size()<10) fake.polls.push_back(*h);
    if(fake.query==-1) {
        poll_entered.set_value();
        poll_release.get_future().wait();
        return ZE_RESULT_SUCCESS;
    }
    return fake.query;
}
#endif
#ifdef _MSC_VER
#include <intrin.h>
#define __builtin_ia32_pause() _mm_pause()
#elif !defined(__i386__) && !defined(__x86_64__)
#define __builtin_ia32_pause() ((void)0)
#endif
#include "a770_events.hpp"

template<class F> void fails(const char* text,F f) {
    try { f(); }
    catch(const std::runtime_error& e) {CHECK(std::string(e.what()).find(text)!=std::string::npos); return;}
    throw std::logic_error(std::string("missing failure: ")+text);
}

using strata::core::A770Events;
int main() try {
    sycl::queue q;
    {
        float x[] = {1, -1, 0, 2}, w[] = {0.75f, 0.25f, 1, 0};
        int32_t ids[] = {0, 255, 1, 2};
        auto valid = [&]{ return strata::core::a770_valid_route(x, 4, ids, w, 2, 2, 256); };
        CHECK(valid());
        w[2] = 0; CHECK(!valid());
        w[2] = 1; w[3] = -0.125f; CHECK(!valid());
        w[3] = 0;
        ids[1] = 256; CHECK(!valid());
        ids[1] = -1; CHECK(!valid());
        ids[1] = 255;
        x[3] = std::numeric_limits<float>::quiet_NaN(); CHECK(!valid());
        x[3] = 1; w[1] = -std::numeric_limits<float>::infinity(); CHECK(!valid());
    }
#ifndef STRATA_SYCL_A770_EVENTS
    A770Events events;
    fails("STRATA_SYCL_A770_EVENTS=ON",[&]{events.init(q,2);});
    CHECK(!events.recorded() && events.cancel());
#else
    for(auto bad : {sycl::queue{false}, sycl::queue{true,sycl::backend::other},
                    sycl::queue{true,q.api,"Intel Arc B580"}}) {
        A770Events events;
        fails("in-order",[&]{events.init(bad,2);});
        CHECK(!fake.pool);
    }
    {
        A770Events e;
        fake.fail_create=3;
        fails("creation",[&]{e.init(q,3);});
        CHECK(fake.live==3);
    }
    CHECK(!fake.pool && !fake.live);
    fake={};
    {
        A770Events e;
        e.init(q,2);
        CHECK(fake.live==4);
        e.capturing();
        CHECK(!e.recorded());
        for(int i=0;i<2;i++){e.record(q,i,true); e.record(q,i,false);}
        CHECK(e.recorded() && fake.commands==std::vector<int>({1,-2,3,-4}));
        fake.barrier=ERROR_RC;
        e.record(q,1,false);
        CHECK(!e.recorded());
        fake.barrier=0;
        e.record(q,1,false);
        CHECK(e.recorded());
        for(int replay=0;replay<2;replay++) {
            e.begin();
            fails("invalid",[&]{e.begin();});
            fails("order",[&]{e.wait_route(1);});
            e.wait_route(0); e.publish();
            e.wait_route(1); e.publish();
        }
        CHECK(fake.resets==std::vector<int>({0,2,1,3,0,2,1,3}));
        CHECK(fake.polls==std::vector<int>({0,2,0,2}));
        CHECK(fake.signals==std::vector<int>({1,3,1,3}));
    }
    CHECK(!fake.pool && !fake.live);
    fake={};
    {
        A770Events e;
        e.init(q,3); e.begin();
        e.wait_route(0); e.publish();
        fake.fail_signal=3;
        e.wait_route(1);
        fails("signal merge",[&]{e.publish();});
        CHECK(!e.cancel());
        CHECK(fake.signals==std::vector<int>({1,3,3,5})); // failed signal cannot strand later layers
        fails("cancelled",[&]{e.publish();});
        fails("cancelled",[&]{e.wait_route(1);});
        fails("invalid",[&]{e.begin();});
    }
    CHECK(!fake.pool && !fake.live);
    fake={};
    {
        A770Events e;
        e.init(q,2); e.begin();
        fake.query=ERROR_RC;
        fails("query route",[&]{e.wait_route(0);});
        fake.query=ZE_RESULT_NOT_READY;
        auto start=std::chrono::steady_clock::now();
        fails("timeout at layer 0",[&]{e.wait_route(0);});
        CHECK(std::chrono::steady_clock::now()-start>=std::chrono::milliseconds(500));
        CHECK(e.cancel() && e.cancel());
        CHECK(fake.signals==std::vector<int>({1,3}));
        fails("invalid",[&]{e.begin();});
    }
    CHECK(!fake.pool && !fake.live);
    fake={};
    {
        // The watchdog must release all waits while a route query is blocked.
        // A late successful query must not allow another publication.
        A770Events e;
        e.init(q,2); e.begin();
        fake.query=-1;
        auto route=std::async(std::launch::async,[&]{e.wait_route(0);});
        poll_entered.get_future().wait();
        CHECK(e.cancel());
        poll_release.set_value();
        route.get();
        fails("cancelled",[&]{e.publish();});
        CHECK(fake.signals==std::vector<int>({1,3}));
    }
    CHECK(!fake.pool && !fake.live);
    fake={};
    {
        A770Events e;
        e.init(q,1);
        fake.fail_reset=1;
        fails("reset merge",[&]{e.begin();});
    }
    CHECK(!fake.pool && !fake.live);
#endif
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
