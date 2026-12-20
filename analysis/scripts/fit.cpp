// Search a smooth signed-distance field for the centres and poses of interlocking pieces.
// Our coordinates are in the 2x rectified image. Sides are top, right, bottom, left.
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <thread>
#include <atomic>
using namespace std;
struct Piece {
  float x,y,a,w,h;
  int flat;
  float value;
};
struct Field {
  const float *f; int width,height;
  inline float at(float x,float y)const {
    int i=int(x+0.5f), j=int(y+0.5f);
    if((unsigned)i>=width || (unsigned)j>=height) return -24;
    return f[j*width+i];
  }
};
constexpr float PI=3.14159265f;
struct Point {float x,y;};
struct Model {
  Field image;
  bool flexible=false;
  // x along an edge (clockwise), y towards exterior.
  inline float match(const Piece& b, int k,bool flat,float cs,float sn,int step,bool reverse=false)const {
    float u=k%2 ? b.h : b.w;
    float v=k%2 ? b.w : b.h;
    float e=((k%2!=0)!=reverse) ? 1 : -1;
    float ax=k%2?-sn:cs, ay=k%2?cs:sn;
    if(k>=2){ax=-ax;ay=-ay;}
    float x=b.x+ay*v*.5f, y=b.y-ax*v*.5f;
    float val=0;int count=0;
    auto sample=[&](float i,float j,float nx,float ny){
      float px=x+ax*i+ay*j,py=y+ay*i-ax*j;
      float fx=ax*nx+ay*ny,fy=ay*nx-ax*ny;
      float a=image.at(px,py);
      float m=image.at(px-fx*6,py-fy*6);
      float n=image.at(px+fx*6,py+fy*6);
      val+=max(-10.f,8.f-abs(a))+.51f*clamp(m,-12.f,6.f)-.4f*clamp(n,-6.f,6.f);
      count++;
    };
    for(int i=0;i<8;i+=step){
      float p=u*(.475f-.041f*i);
      sample(p,0,0,1);sample(-p,0,0,1);
    }
    if(flat){
      for(int i=-4;i<=4;i+=step)sample(i*u*.04f,0,0,1);
    }else {
      static const Point tab[]={{-10,0},{-12,6},{-13,11},{-12,16},{-9,20},{-4,22},{0,23},{4,22},{9,20},{12,16},{13,11},{12,6},{10,0}};
      for(int j=1;j<13;j+=step){
        float xx=tab[j].x,yy=tab[j].y;
        float nx=xx/13.f,ny=(yy-10.5f)/12.5f;
        sample(xx,e*yy,e*nx,ny);
      }
    }
    return val/count;
  }
  inline float score(Piece &b,int step,bool allow)const {
    float cs=cosf(b.a),sn=sinf(b.a),v=0;
    int bits=0;
    float gain=0;
    for(int s=0;s<4;s++){
      float a=match(b,s,false,cs,sn,step);
      if(flexible){
        // Interior of a joined die. Allow one tab/socket to break the
        // conventional alternation, subject to a measured improvement.
        float d=match(b,s,false,cs,sn,step,true)-a-1.8f;
        if(d>gain){gain=d;bits=1<<s;}
      }else if(allow){
        float d=match(b,s,true,cs,sn,step)-3.6f;
        if(d>a){a=d;bits|=1<<s;}
      }
      v+=a;
    }
    b.flat=bits;
    v+=gain;
    float dim=(b.w+b.h-173),aspect=(abs(b.w-b.h)-12);
    return b.value=v*.25f-.0028f*dim*dim-.00145f*aspect*aspect-.20f*max(0.f,14-image.at(b.x,b.y));
  }
  void refine(Piece& b,int start)const{
    for(int level=start;level<5;level++){
      float dx=9.f*powf(.50f,level),da=dx/55.f;
      int step=level>1?1:2;
      score(b,step,true);
      for(int i=0;i<5;i++){
        Piece best=b;
        for(int k=0;k<9;k++)for(int sign:{-1,1}){
          Piece p=b;float change=sign*dx;
          if(k==0)p.x+=change;
          if(k==1)p.y+=change;
          if(k==2)p.a+=sign*da;
          if(k==3)p.w+=change;
          if(k==4)p.h+=change;
          if(k>=5){
            float a=b.a+(k-5)*PI*.5f;
            p.x+=change*.5f*cosf(a);p.y+=change*.5f*sinf(a);
            (k%2?p.w:p.h)+=k>6?-change:change;
          }
          if(p.w<61||p.w>112||p.h<61||p.h>112)continue;
          if(score(p,step,true)>best.value)best=p;
        }
        if(best.value<=b.value)break;
        b=best;
      }
    }
  }
  Piece fit(float x,float y)const{
    vector<Piece> list;
    for(int dy=-18;dy<=18;dy+=9)for(int dx=-18;dx<=18;dx+=9){
      if(image.at(x+dx,y+dy)<9)continue;
      for(int k=0;k<24;k++)for(int f:{-1,1}){
        Piece b={x+dx,y+dy,PI*k/24.f,86.f+f*6,86.f-f*6,0,0};
        score(b,3,false);
        list.push_back(b);
      }
    }
    sort(list.begin(),list.end(),[](auto&a,auto&b){return a.value>b.value;});
    Piece best={x,y,0,88,84,0,-100};
    vector<Piece> starts;
    if(flexible) {
      Piece initial={x,y,0,86,86,0,0};
      refine(initial,0);
      best=initial;
    }
    for(Piece p:list){
      bool ok=true;
      for(auto s:starts)if(abs(sinf(p.a-s.a))<.24f&&hypot(p.x-s.x,p.y-s.y)<16)ok=false;
      if(!ok)continue;
      starts.push_back(p);refine(p,0);
      if(p.value>best.value)best=p;
      if(starts.size()>=(flexible?12:5) || best.value>10.8f)break;
    }
    return best;
  }
};
static void run(const float *field, int width,int height,const float *centres,int n,float *out,bool flexible) {
  Model model{{field,width,height},flexible};
  atomic<int> next{0};vector<thread> threads;
  for(int k=0;k<6;k++)threads.emplace_back([&](){
    while(true){
      int i=next.fetch_add(1);if(i>=n)break;
      Piece p=model.fit(centres[2*i],centres[2*i+1]);
      float *a=out+7*i;
      a[0]=p.x;a[1]=p.y;a[2]=p.a;a[3]=p.w;a[4]=p.h;a[5]=p.flat;a[6]=p.value;
    }
  });
  for(auto& t:threads)t.join();
}
extern "C" void search(const float *field,int w,int h,const float *xy,int n,float *out) {
  run(field,w,h,xy,n,out,false);
}
extern "C" void searchFlexible(const float *field,int w,int h,const float *xy,int n,float *out) {
  run(field,w,h,xy,n,out,true);
}
