/* Optional plain-C evidence kernels. No OpenCV/Python ABI or runtime dependency.
 * LSD detection and the final robust SVD remain in their existing implementations.
 * Compile without fast-math/FMA contraction: operation order is part of evidence.
 */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
#define API __declspec(dllexport)
#else
#define API __attribute__((visibility("default")))
#endif

#define MAX_PROBES 2048
typedef struct { double x0,x1,y0,slope,contrast; int polarity; } Edge;
typedef int (*Remapper)(int,int,int,const float*,const float*,float*);
typedef struct {
    double x[MAX_PROBES],a[MAX_PROBES],b[MAX_PROBES],width[MAX_PROBES];
    double middle[MAX_PROBES],outside[MAX_PROBES],along[MAX_PROBES];
    double anchorx[MAX_PROBES],anchory[MAX_PROBES],values[MAX_PROBES];
    float mx[5*MAX_PROBES],my[5*MAX_PROBES],sampled[5*MAX_PROBES];
    int good[MAX_PROBES];
} Scratch;

API int wl_abi_version(void) { return 1; }
API int wl_workspace_elements(void) { return 5*MAX_PROBES; }

static double order_value(const int *hist, int rank) {
    int sum=0, v;
    for(v=0;v<256;v++){ sum+=hist[v]; if(sum>rank)return (double)v; }
    return 255.;
}
static double percentile(const int *hist, int count, double q) {
    double index=(count-1)*q, fraction=index-floor(index);
    double a=order_value(hist,(int)floor(index));
    double b=order_value(hist,(int)ceil(index));
    /* NumPy _lerp chooses the numerically stable endpoint for fraction>=.5. */
    return fraction>=.5 ? b-(b-a)*(1.-fraction) : a+(b-a)*fraction;
}
static float add32(float a,float b){ volatile float out=a+b; return out; }
static float sub32(float a,float b){ volatile float out=a-b; return out; }
static float mul32(float a,float b){ volatile float out=a*b; return out; }
static float div32(float a,float b){ volatile float out=a/b; return out; }

/* Return 0=normalized, 1=too few valid pixels, 2=too little contrast,
 * -2=non-integral/out-of-range tile (caller uses the general Python path). */
API int wl_normalize(const float *gray,const float *valid,int count,
                     double minimum,int float64_arithmetic,uint8_t *output,
                     double *dynamic) {
    int hist[256]={0}, n=0, i; double low,high,gain,fill=0.; int invalid=0;
    for(i=0;i<count;i++){
        float v=gray[i];
        if(!isfinite(v) || v<0.f || v>255.f || v!=(float)(int)v)return -2;
        if(valid[i]!=0.f){hist[(int)v]++;n++;}else invalid=1;
    }
    if(n<32){*dynamic=0.;return 1;}
    low=percentile(hist,n,.05); high=percentile(hist,n,.98); *dynamic=high-low;
    if(*dynamic<minimum)return 2;
    gain=220./fmax(*dynamic,1.); if(gain>12.)gain=12.;
    if(invalid){
        /* np.median(float32) returns float32; integer-valued medians exact. */
        double median=.5*(order_value(hist,(n-1)/2)+order_value(hist,n/2));
        fill=(median-low)*gain+15.;
    }
    for(i=0;i<count;i++){
        double value;
        if(valid[i]==0.f)value=float64_arithmetic ? fill : (float)fill;
        else if(float64_arithmetic)value=((double)gray[i]-low)*gain+15.;
        else value=add32(mul32(sub32(gray[i],(float)low),(float)gain),15.f);
        if(value<0.)value=0.;else if(value>255.)value=255.;
        output[i]=(uint8_t)value;
    }
    return 0;
}

static int compare_double(const void *a,const void *b){
    double x=*(const double*)a,y=*(const double*)b; return (x>y)-(x<y);
}
static double median(double *values,int count){
    qsort(values,(size_t)count,sizeof(double),compare_double);
    return .5*(values[(count-1)/2]+values[count/2]);
}
/* Preserve actual installed OpenCV interpolation, including IPP's float-map
 * path and SIMD tail shape. The callback sees the exact original row count. */
static int remap_rows(Scratch *s,Remapper remapper,int plane,int rows,int columns){
    int row,i;
    for(row=0;row<rows;row++)for(i=0;i<columns;i++)s->mx[row*columns+i]=(float)s->x[i];
    return remapper(plane,rows,columns,s->mx,s->my,s->sampled);
}
static double edge_y(const Edge *e,double x){return e->y0+(x-e->x0)*e->slope;}
static int arange_count(double start,double stop,double step){
    double n=ceil((stop-start)/step); if(n<0.)return 0; if(n>MAX_PROBES)return -1;return (int)n;
}
static double arange_at(double start,double step,int index){
    if(index==0)return start; if(index==1)return start+step;
    return start+(double)index*((start+step)-start);
}
static double quality(float contrast,int float32_quality){
    return float32_quality ? (double)div32(contrast,add32(contrast,10.f))
                           : (double)contrast/((double)contrast+10.);
}
static int emit(double *out,int capacity,int *count,double px,double py,double along,
                double offset,double q,double width,double nx,double ny,int paired){
    double *r;
    if(*count>=capacity)return -4;
    r=out+9*(*count);r[0]=px;r[1]=py;r[2]=along;r[3]=offset;r[4]=q;
    r[5]=width;r[6]=nx;r[7]=ny;r[8]=(double)paired;(*count)++;return 0;
}

/* Options: angle_tangent,min_length,min_edge_contrast,spacing,radius,
 * along_start,search_radius,min_contrast,max_pair_width,min_pair_overlap,
 * single_edge_max_offset,bin_origin,p0x,p0y,dx,dy,nx,ny,length,width0,width1.
 * Return record count, or negative unsupported/capacity/allocation error.
 * Records: point x/y, along, offset, quality, raw width, observed slope, unused,
 * paired. Python finalizes width normals using its faithfully-rounded hypot.
 */
API int wl_records(const float *gray,const float *valid,int rows,int cols,
                   const double *lines,int line_count,const double *o,
                   int float32_quality,double *out,int capacity,int *edge_count,
                   Remapper remapper){
    Edge *edges; Scratch *s;int ecount=0,li,ei,ej,count=0,ret=0;
    double spacing=o[3],radius=o[4],begin=o[5],p0x=o[12],p0y=o[13];
    double dx=o[14],dy=o[15],nx=o[16],ny=o[17],length=o[18];
    if(rows<1||cols<1||line_count<0||line_count>4096)return -2;
    for(li=0;li<rows*cols;li++)if(!isfinite(gray[li])||gray[li]<0.f||gray[li]>255.f||
        gray[li]!=(float)(int)gray[li]||(valid[li]!=0.f&&valid[li]!=1.f))return -2;
    edges=(Edge*)malloc((size_t)(line_count+1)*sizeof(Edge));if(!edges)return -3;
    s=(Scratch*)malloc(sizeof(Scratch));if(!s){free(edges);return -3;}
    for(li=0;li<line_count;li++){
        const double *line=lines+4*li;double x0=line[0],y0=line[1],x1=line[2],y1=line[3];
        double span,slope,start,stop,step,contrast;int n,i,good=0;
        if(!isfinite(x0)||!isfinite(y0)||!isfinite(x1)||!isfinite(y1))continue;
        if(x1<x0){double temp=x0;x0=x1;x1=temp;temp=y0;y0=y1;y1=temp;}
        span=x1-x0;if(span<o[1]||fabs(y1-y0)>o[0]*span)continue;
        slope=(y1-y0)/span;if(span/spacing>MAX_PROBES){ret=-2;goto done;}
        n=(int)(span/spacing);if(n<5)n=5;
        start=x0+1.;stop=x1-1.;step=(stop-start)/(n-1);
        for(i=0;i<n;i++){
            double x=i==n-1?stop:start+(double)i*step,y=y0+(x-x0)*slope;
            s->x[i]=x;s->a[i]=y;s->my[i]=(float)(y-2.);s->my[n+i]=(float)(y+2.);
        }
        if(remap_rows(s,remapper,1,2,n)<0){ret=-5;goto done;}
        for(i=0;i<n;i++){s->good[i]=s->sampled[i]>=1.f-1e-6f&&s->sampled[n+i]>=1.f-1e-6f;good+=s->good[i];}
        if(good<4||good<(int)ceil(.7*n))continue;
        for(i=0;i<n;i++){s->my[i]=(float)(s->a[i]+2.);s->my[n+i]=(float)(s->a[i]-2.);}
        if(remap_rows(s,remapper,0,2,n)<0){ret=-5;goto done;}
        good=0;for(i=0;i<n;i++)if(s->good[i])s->values[good++]=(double)sub32(s->sampled[i],s->sampled[n+i]);
        /* np.median on the float32 difference array rounds an even mean. */
        contrast=(double)(float)median(s->values,good);if(fabs(contrast)<o[2])continue;
        edges[ecount].x0=x0;edges[ecount].x1=x1;edges[ecount].y0=y0;
        edges[ecount].slope=slope;edges[ecount].polarity=contrast>0.?1:-1;
        edges[ecount].contrast=fabs(contrast);ecount++;
    }
    *edge_count=ecount;
    for(ei=0;ei<ecount;ei++){
        Edge *first=edges+ei;if(first->polarity!=1)continue;
        for(ej=0;ej<ecount;ej++){
            Edge *second=edges+ej;double left,right,start,stop,os;int n,i,base,good=0;
            if(second->polarity!=-1)continue;
            left=fmax(first->x0,second->x0);right=fmin(first->x1,second->x1);
            if(right-left<o[9])continue;
            start=left+2.;stop=right-1.;n=arange_count(start,stop,spacing);if(n<0){ret=-2;goto done;}if(n<3)continue;
            os=.5*(first->slope+second->slope);base=count;
            for(i=0;i<n;i++){
                double x=arange_at(start,spacing,i),upper=edge_y(first,x),lower=edge_y(second,x);
                double width=lower-upper,middle=(upper+lower)*.5,outside=fmax(2.,fmin(4.,.3*width));
                s->x[i]=x;s->a[i]=upper;s->b[i]=lower;s->width[i]=width;s->middle[i]=middle;s->outside[i]=outside;
                s->good[i]=width>=1.&&width<=o[8]&&fabs(middle-radius)<=o[6];good+=s->good[i];
                s->my[i]=(float)middle;s->my[n+i]=(float)(upper-outside);s->my[2*n+i]=(float)(lower+outside);
                s->my[3*n+i]=(float)(upper+.25*width);s->my[4*n+i]=(float)(lower-.25*width);
            }
            if(good<3)continue;
            if(remap_rows(s,remapper,1,5,n)<0){ret=-5;goto done;}
            good=0;for(i=0;i<n;i++){
                int row;for(row=0;row<5;row++)if(s->sampled[row*n+i]<1.f-1e-6f)s->good[i]=0;good+=s->good[i];
            }
            if(good<3)continue;
            for(i=0;i<n;i++){
                s->my[i]=(float)(s->a[i]+.3*s->width[i]);s->my[n+i]=(float)s->middle[i];
                s->my[2*n+i]=(float)(s->b[i]-.3*s->width[i]);s->my[3*n+i]=(float)(s->a[i]-s->outside[i]);
                s->my[4*n+i]=(float)(s->b[i]+s->outside[i]);
            }
            if(remap_rows(s,remapper,0,5,n)<0){ret=-5;goto done;}
            for(i=0;i<n;i++){
                double along,offset,q;float contrast;
                if(!s->good[i])continue;
                contrast=sub32(fminf(fminf(s->sampled[i],s->sampled[n+i]),s->sampled[2*n+i]),fmaxf(s->sampled[3*n+i],s->sampled[4*n+i]));
                if(contrast<o[7])continue;
                along=begin+s->x[i];offset=s->middle[i]-radius;q=quality(contrast,float32_quality);
                ret=emit(out,capacity,&count,(p0x+along*dx)+offset*nx,(p0y+along*dy)+offset*ny,
                         along,offset,q,s->width[i],os,0.,1);if(ret<0)goto done;
            }
            if(count-base<3)count=base;
        }
    }
    {
        int pair_count=count;
        for(ei=0;ei<ecount;ei++){
            Edge *edge=edges+ei;double start=edge->x0+2.,stop=edge->x1-1.;int n=arange_count(start,stop,spacing),i,good=0;
            if(n<0){ret=-2;goto done;}if(n<3)continue;
            for(i=0;i<n;i++){
                double x=arange_at(start,spacing,i),along=begin+x,bin=floor((along-o[11])/spacing);
                double anchorx,anchory,fraction,expected,center,outside;int j,covered=0;
                for(j=0;j<pair_count;j++)if(floor((out[j*9+2]-o[11])/spacing)==bin){covered=1;break;}
                anchorx=p0x+along*dx;anchory=p0y+along*dy;
                fraction=((anchorx-p0x)*dx+(anchory-p0y)*dy)/length;
                expected=o[19]+fraction*(o[20]-o[19]);if(expected<.5)expected=.5;else if(expected>4096.)expected=4096.;
                center=edge_y(edge,x)+edge->polarity*.5*expected;outside=edge_y(edge,x)-edge->polarity*3.;
                s->x[i]=x;s->along[i]=along;s->anchorx[i]=anchorx;s->anchory[i]=anchory;s->middle[i]=center;
                s->my[i]=(float)center;s->my[n+i]=(float)outside;
                s->good[i]=!covered&&fabs(center-radius)<=o[10];good+=s->good[i];
            }
            if(!good)continue;
            if(remap_rows(s,remapper,1,2,n)<0){ret=-5;goto done;}
            good=0;for(i=0;i<n;i++){
                if(s->sampled[i]<1.f-1e-6f||s->sampled[n+i]<1.f-1e-6f)s->good[i]=0;good+=s->good[i];
            }
            if(!good)continue;
            if(remap_rows(s,remapper,0,2,n)<0){ret=-5;goto done;}
            for(i=0;i<n;i++){
                double offset,q;float contrast;if(!s->good[i])continue;
                contrast=sub32(s->sampled[i],s->sampled[n+i]);if(contrast<o[7])continue;
                offset=s->middle[i]-radius;q=.6*quality(contrast,float32_quality);
                ret=emit(out,capacity,&count,s->anchorx[i]+offset*nx,s->anchory[i]+offset*ny,s->along[i],offset,q,0.,0.,0.,0);if(ret<0)goto done;
            }
        }
    }
    ret=count;
done:
    free(s);free(edges);return ret;
}
