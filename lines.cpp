#include <cmath>
#include <algorithm>
#include <cstdint>
#include <vector>
using namespace std;
inline float clip(float x){return min(1.f,max(0.f,x));}
inline float smooth(float t){t=clip(t);return t*t*(3-2*t);}
inline void stroke(unsigned char *out,int w,int h,int x,float y,float fin,float radius,float luma,float glow){
  if (x<0||x>=w)return;
  float mid=(y+fin)*.5f, d=abs(fin-y)*.5f;
  float r=min(sqrt(1+4*d*d)*radius,radius+d);
  float alpha=min(1.f,1.35f*radius/r+.35f);
  r=max(r,d+.2f);
  int lo=max(0,(int)floorf(mid-r-1)),hi=min(h-1,(int)ceilf(mid+r+1));
  float k=1/(.4f+r);
  for(int j=lo;j<=hi;++j){
    float dist=abs(mid-j);
    float aa=clip(r+.5f-dist);
    float a=clip(1.0f-dist*k*.68f);
    int val=(int)(luma*(aa*alpha+glow*a*a));
    unsigned char& z=out[j*w+x];
    z=max((int)z,min(val,255));
  }
}
extern "C" void draw(unsigned char *out, int w,int h,float *sig,int rows,int cols,int xleft,float top,float height,
                 float phase, float beat, float strength,float morph, float edge, float freq, float gain, float push) {
  // Carrier displacement is separate from brightness. Brightness comes
  // solely from the non-uniform trigonometric fit in Python.
  const float dy=height/rows;
  vector<float> a(cols),b(cols),c(cols),d(cols),e(cols),f(cols),window(cols);
  for(int x=0;x<cols;++x){
    float X=.9f*((x+.5f)/cols-.5f);
    a[x]=sin(14.1347251417f*X-phase); b[x]=cos(14.1347251417f*X-phase);
    c[x]=sin(21.0220396388f*X+phase*.54f); d[x]=cos(21.0220396388f*X+phase*.54f);
    e[x]=sin(freq*X-phase*1.6f);f[x]=cos(freq*X-phase*1.6f);
    window[x]=smooth(min(x,cols-x-1)*1.0f/edge);
  }
  for(int j=0;j<rows;j++){
    float row=(j+.5f)/rows;
    float base=top+height*row;
    float ang1=9.7f*row+.27f*phase;
    float ang2=15.8f*row+.63f*phase;
    float ang3=4.2f*row+.15f*phase;
    float A=cos(ang1),B=sin(ang1),C=cos(ang2),D=sin(ang2),E=cos(ang3),F=sin(ang3);
    float y0=0;
    for(int x=0;x<cols;++x){
      float z=sig[j*cols+x]/255.f;
      float lum=clip(z);
      float noise=.60f*(A*a[x]+B*b[x])+.26f*(C*c[x]+D*d[x])+.14f*(E*e[x]+F*f[x]);
      float shake=noise*(strength*(1.f-.7f*lum)+morph);
      float y=base + dy*push*(.5f-min(1.18f,max(-.18f,z))) + shake;
      float light=(.117f+.84f*lum +.032f*noise +.019f*beat+min(.3f,abs(z-lum)*.7f))*gain;
      float width=(.62f+(.258f*dy)*lum+.22f*beat*lum);
      if(!x)y0=y;
      float bright=255*light*window[x];
      if (abs(y-y0)>.55f) bright=max(bright, min(242.f,bright+35.f*min(3.f,abs(y-y0)))*window[x]*gain);
      stroke(out,w,h,x+xleft,y0,y,width,bright,.11f);
      y0=y;
    }
  }
}
extern "C" void tracer(unsigned char *out,int w,int h,int xleft,float* Y,int len,float *luma,float radius) {
  for(int i=0;i<len;i++)
   stroke(out,w,h,xleft+i,Y[max(0,i-1)],Y[i],radius,luma[i],.06f);
}
