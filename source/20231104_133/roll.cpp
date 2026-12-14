#include <mujoco/mujoco.h>
#include <cstring>
#include <algorithm>
extern "C" void forward(mjModel* m,mjData* d,int start,int stop,double* plan,double* gains,double* bias,int* lag,double* perturb,double* output){
 int ids[]={4,6,8,9,11,13,14,15,17,19,20,21,23,25,26,27,29,32,33,34,36};
 for(int k=start;k<=stop;k++){
  if(k%10==0){
   mj_kinematics(m,d);
   memcpy(output,d->qpos,14*sizeof(double));
   output+=14;
   for(int h=0;h<2;h++)for(auto id:ids){
    mju_copy3(output,d->xpos+3*(id+34*h));
    output+=3;
   }
  }
  if(k==stop)break;
  for(int h=0;h<2;h++){
   auto u=plan+58*lag[k]+29*h;
   auto q=d->qpos+14+29*h;
   auto v=d->qvel+12+28*h;
   auto f=d->qfrc_applied+12+28*h;
   auto g=gains+4*h;
   mju_subQuat(f+3,u+3,q+3);
   for(int j=0;j<3;j++){
    f[j]=g[0]*(u[j]-q[j])-g[1]*v[j];
    f[j+3]=g[2]*f[j+3]-g[3]*v[j+3];
   }
   for(int j=0;j<22;j++) d->ctrl[22*h+j]=u[7+j]-bias[22*h+j];
  }
  memcpy(d->xfrc_applied+6,perturb+12*k,12*sizeof(double));
  mj_step(m,d);
 }
}
