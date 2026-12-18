// add finite-projected 3D atomic potentials to slices. tab[iz*nr+ir]: cumulative int_0^z V(sqrt(r^2+z^2))dz, z>=0, r on linear grid
#include <math.h>
#include <string.h>
#include <stdlib.h>
static inline void row(const float*tab,int nz,int nr,double dz,double z,float sgn,float*out){
  double a=fabs(z)/dz; float s=(z<0)?-sgn:sgn; int i=(int)a; float f=a-i; if(i>=nz-1){i=nz-2;f=1;}
  const float*p=tab+(size_t)i*nr,*q=p+nr; for(int k=0;k<nr;k++) out[k]+=s*((1-f)*p[k]+f*q[k]); }
void build(int na,const double*xyz,const int*sp,const float*tabs,int nz,int nr,double dzt,double drt,
           int n,double px,int ns,double sdz,double rc,float*V){
  float*rw=malloc(sizeof(float)*(nr+2)); int R=(int)ceil(rc/px);
  for(int a=0;a<na;a++){ double x=xyz[3*a]/px,y=xyz[3*a+1]/px,z=xyz[3*a+2]; const float*tab=tabs+(size_t)sp[a]*nz*nr;
    int s0=floor((z-rc)/sdz),s1=floor((z+rc)/sdz); if(s0<0)s0=0; if(s1>ns-1)s1=ns-1;
    int cx=lround(x),cy=lround(y);
    for(int s=s0;s<=s1;s++){ memset(rw,0,sizeof(float)*(nr+2)); row(tab,nz,nr,dzt,(s+1)*sdz-z,1,rw); row(tab,nz,nr,dzt,s*sdz-z,-1,rw);
      double zn=0; if(z<s*sdz) zn=s*sdz-z; else if(z>(s+1)*sdz) zn=z-(s+1)*sdz; double r2m=rc*rc-zn*zn; if(r2m<=0)continue;
      float*S=V+(size_t)s*n*n; float ip=px/drt;
      for(int i=-R;i<=R;i++){ float dx=(cx+i-x); double w2=r2m/(px*px)-dx*dx; if(w2<=0)continue; int W=(int)sqrt(w2); int ii=((cx+i)%n+n)%n; float*L=S+(size_t)ii*n;
        static __thread float buf[512]; int m=2*W+1; float d2=dx*dx; float oy=cy-W-y;
        for(int j=0;j<m;j++){ float dy=oy+j; float r=sqrtf(d2+dy*dy)*ip; int k=(int)r; k=k<nr-1?k:nr-2; float f=r-k; buf[j]=rw[k]+f*(rw[k+1]-rw[k]); }
        int j0=((cy-W)%n+n)%n; for(int j=0;j<m;j++){ L[j0]+=buf[j]; if(++j0==n)j0=0; } } } }
  free(rw); }
