// Joint seam optimisation. A token encodes the piece and the side facing north.
#include <cmath>
#include <random>
#include <algorithm>
#include <array>
#include <vector>
#include <thread>
#include <numeric>
using namespace std;
constexpr int W=40,H=25,N=W*H,S=4*N;
int side(int t,int k){return (t&~3)+((t+k)&3);}
int pos(int x,int y){return y*W+x;}
int phase(int i){return (i/W+i%W)&1;}
int rim(int i){return (i<W)+2*(i%W==W-1)+4*(i>=N-W)+8*(i%W==0);}
int adjacent(int i,int k){
  if(rim(i)&(1<<k))return -1;
  int d[4]={-W,1,W,-1};return i+d[k];
}
struct Solver {
  const float *cost,*bias;
  const int *near;
  int *grid;
  int loc[N];
  mt19937 gen;
  vector<int> group[16];
  int pick(int n){return int(gen()%n);}
  float edge(int a,int b,int k){return cost[S*side(a,k)+side(b,k+2)];}
  float local(int i,int t,int skip=-1){
    float z=bias[t];
    for(int k=0;k<4;k++){
      int j=adjacent(i,k);
      if(j>=0&&j!=skip)z+=edge(t,grid[j],k);
    }
    return z;
  }
  bool accept(float d,float T){return d<=0||gen()<mt19937::max()*expf(-d/T);}
  float energy(){
    float tot=0;
    for(int i=0;i<N;i++){
      tot+=bias[grid[i]];
      for(int k=1;k<=2;k++){
        int j=adjacent(i,k);
        if(j>=0)tot+=edge(grid[i],grid[j],k);
      }
    }
    return tot;
  }
  void block(float T){
    int w=1+pick(4),h=1+pick(4);
    int x=1+pick(W-1-w),y=1+pick(H-1-h);
    int u=1+pick(W-1-w),v=1+pick(H-1-h);
    if(abs(u-x)<=w&&abs(y-v)<=h)return;
    if((u+v+x+y)%2)return;
    float d=0;
    for(int j=0;j<h;j++)for(int i=0;i<w;i++){
      int a=pos(x+i,y+j),b=pos(u+i,v+j);
      for(int k=0;k<4;k++)if((!k&&!j)||(k==1&&i==w-1)||(k==2&&j==h-1)||(k==3&&!i)){
        int l=grid[adjacent(a,k)],r=grid[adjacent(b,k)];
        d+=edge(grid[b],l,k)+edge(grid[a],r,k)-edge(grid[a],l,k)-edge(grid[b],r,k);
      }
    }
    if(accept(d,T))for(int j=0;j<h;j++)for(int i=0;i<w;i++){
      int a=pos(x+i,y+j),b=pos(u+i,v+j);
      swap(grid[a],grid[b]);loc[grid[a]/4]=a;loc[grid[b]/4]=b;
    }
  }
  void run(int iterations,int seed){
    gen.seed(seed);
    for(int i=0;i<N;i++){group[rim(i)].push_back(i);loc[grid[i]/4]=i;}
    float best=energy();
    array<int,N> record;copy(grid,grid+N,record.begin());
    for(int it=0;it<iterations;it++){
      if(it%10000==0){
        float e=energy();
        if(e<best){best=e;copy(grid,grid+N,record.begin());}
      }
      float T=.57f*expf(-5.6f*it/iterations);
      int mode=pick(100);
      if(mode<9){block(T);continue;}
      int i=pick(N),j=i,a=grid[i],b=a,ai=a,bj=a;
      if(mode<19){
        if(rim(i))continue;
        ai=side(a,2);
      }else if(mode<66){
        int k=pick(4),p=adjacent(i,k);if(p<0)continue;
        int z=near[side(grid[p],k+2)*24+pick(1+pick(24))];
        j=loc[z/4];b=grid[j];
        if(rim(i)!=rim(j)||i==j)continue;
        ai=side(z,-k);
        if(rim(i)&&ai!=b)continue;
        bj=rim(i)?a:side(a,(phase(i)^phase(j))+2*pick(2));
      }else{
        auto& v=group[rim(i)];
        j=v[pick(int(v.size()))];if(i==j)continue;
        b=grid[j];
        if(rim(i)&&phase(i)!=phase(j))continue;
        int f=phase(i)^phase(j);
        ai=rim(i)?b:side(b,f+2*pick(2));
        bj=rim(i)?a:side(a,f+2*pick(2));
      }
      if((ai^a)&1)continue;
      float d=local(i,ai,j)-local(i,a,j);
      if(i!=j){
        d+=local(j,bj,i)-local(j,b,i);
        for(int k=0;k<4;k++)if(adjacent(i,k)==j)d+=edge(ai,bj,k)-edge(a,b,k);
      }
      if(accept(d,T)){
        grid[i]=ai;loc[ai/4]=i;
        if(i!=j){grid[j]=bj;loc[bj/4]=j;}
      }
    }
    if(energy()>best)copy(record.begin(),record.end(),grid);
  }
};
extern "C" void solve(float *cost,float *bias,int *near,int *boards,int times,int runs){
  vector<thread> pool;
  for(int k=0;k<runs;k++)pool.emplace_back([=](){
    Solver s{cost,bias,near,boards+N*k};s.run(times,1949+k);
  });
  for(auto& t:pool)t.join();
}
