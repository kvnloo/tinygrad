#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <dlfcn.h>

typedef void *P;
typedef struct {P f; unsigned dims[7]; P *params, *extra;} Args;
_Static_assert(sizeof(Args)==56,"driver ABI");
typedef int (*Driver)();
static Driver kernel,create,add,instantiate,update,launch,destroy,release;
int init19(void){
  P lib=dlopen("libcuda.so.1",RTLD_NOW);
  if(!lib)return 1;
#define GET(x,y) if(!(x=dlsym(lib,#y)))return __LINE__
  GET(kernel,cuLaunchKernel); GET(create,cuGraphCreate); GET(add,cuGraphAddKernelNode);
  GET(instantiate,cuGraphInstantiate_v2); GET(update,cuGraphExecKernelNodeSetParams);
  GET(launch,cuGraphLaunch); GET(destroy,cuGraphDestroy); GET(release,cuGraphExecDestroy);
  return 0;
}
static uint64_t ns(void){struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);return t.tv_sec*1000000000ull+t.tv_nsec;}
#define MAX 1024
typedef struct {Args a; size_t size; unsigned char data[512]; P node;} Node;
typedef struct {P graph,exec,stream; int count; Node saved[MAX]; Args pending[MAX];} State;
static _Thread_local State *states[16];
static _Thread_local int enabled, tracing;
static _Thread_local uint64_t counters[9];
void mode19(int on,int trace){enabled=on;tracing=trace;}
void stats19(uint64_t *out){memcpy(out,counters,sizeof(counters));}
static void check(int rc){if(rc){fprintf(stderr,"O19 CUDA error %d\n",rc);abort();}}
static void direct(Args a,P s){
  unsigned *d=a.dims;
  counters[0]++;
  check(kernel(a.f,d[0],d[1],d[2],d[3],d[4],d[5],d[6],s,a.params,a.extra));
}
static void fallback(State *state,int n,P s){
  counters[5]++;
  for(int i=0;i<n;i++)direct(state->pending[i],s);
}
int submit19(P f,unsigned x,unsigned y,unsigned z,unsigned a,unsigned b,unsigned c,unsigned sm,P s,P *params,P *extra,int i,int n){
  Args arg={f,{x,y,z,a,b,c,sm},params,extra};
  if(tracing){
    size_t size=*(size_t*)extra[3];
    fprintf(stderr,"K19 %p %zu ",f,size);
    for(size_t j=0;j<size;j++)fprintf(stderr,"%02x",((unsigned char*)extra[1])[j]);
    fputc('\n',stderr);
  }
  int slot=n>>16;
  n&=65535;
  if(!enabled || n<1 || n>MAX || slot>=16){direct(arg,s);return 0;}
  if(!states[slot])states[slot]=calloc(1,sizeof(State));
  State *state=states[slot];
  if(!state)abort();
#define g (*state)
  g.pending[i]=arg;
  if(i!=n-1)return 0;
  uint64_t start=ns();
  if(g.exec && (n!=g.count || s!=g.stream)){fallback(state,n,s);return 0;}
  for(int j=0;j<n;j++){
    Args *p=&g.pending[j];
    if(*(size_t*)p->extra[3]>512 || (g.exec && p->f!=g.saved[j].a.f)){fallback(state,n,s);return 0;}
  }
  if(!g.exec){check(create(&g.graph,0));g.count=n;g.stream=s;}
  for(int j=0;j<n;j++){
    Node *v=&g.saved[j]; Args *p=&g.pending[j];
    size_t size=*(size_t*)p->extra[3];
    if(g.exec && v->size==size && !memcmp(v->a.dims,p->dims,sizeof(p->dims)) && !memcmp(v->data,p->extra[1],size))continue;
    v->a=*p;v->size=size;memcpy(v->data,p->extra[1],size);
    if(!g.exec)check(add(&v->node,g.graph,j?&g.saved[j-1].node:NULL,(size_t)(j!=0),p));
    else{
      uint64_t t=ns();int rc=update(g.exec,v->node,p); counters[2]++;counters[3]+=ns()-t;
      if(rc){check(release(g.exec));check(destroy(g.graph));g.exec=NULL;fallback(state,n,s);return 0;}
    }
  }
  if(!g.exec){check(instantiate(&g.exec,g.graph,NULL,NULL,(size_t)0));counters[4]++;}
  counters[6]+=ns()-start;
  counters[1]++;check(launch(g.exec,s));
  return 0;
}
void reset19(void){
  for(int i=0;i<16;i++){
    State *state=states[i];
    if(!state)continue;
    if(g.exec){check(release(g.exec));check(destroy(g.graph));}
    free(state);states[i]=NULL;
  }
}
int copy19(uint64_t d,uint64_t s,size_t size,P stream){
  static Driver copy;
  if(!copy)copy=dlsym(dlopen("libcuda.so.1",RTLD_NOW),"cuMemcpyAsync");
  uint64_t t=ns();check(copy(d,s,size,stream));counters[7]++;counters[8]+=ns()-t;
  return 0;
}
