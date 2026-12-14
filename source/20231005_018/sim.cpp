#include <mujoco/mujoco.h>
#include <cstring>
extern "C" void roll(const mjModel* m, mjData* d, const double* q0, const double* u, int n, double* out, double* kp, double* contacts, const double* gains) {
    mj_resetData(m,d);
    mju_copy(d->qpos,q0,36);
    mju_copy(d->qvel,q0+36,34);
    mju_copy(d->qacc_warmstart,q0+70,34);
    const int ids[]={38,40,42,43,45,47,48,49,51,53,54,55,57,59,60,61,63,66,67,68,70};
    for(int k=0;k<n;k++,u+=29) {
        mju_copy(d->ctrl,u+7,22);
        double rot[3];
        mju_subQuat(rot,u+3,d->qpos+10);
        for(int i=0;i<3;i++) {
            d->qfrc_applied[6+i]=gains[0]*(u[i]-d->qpos[7+i])-gains[1]*d->qvel[6+i];
            d->qfrc_applied[9+i]=gains[2]*rot[i]-gains[3]*d->qvel[9+i];
        }
        if(k%10==0) {
            mju_copy(out,d->qpos,36);
            out+=36;
        }
        mj_step(m,d);
        if(k%10==0){
            for(int id:ids) {
                mju_copy3(kp,d->xpos+3*(id-35));
                kp+=3;
            }
            for(int j=0;j<d->ncon;j++){
                const mjContact& c=d->contact[j];
                int a=m->geom_bodyid[c.geom[0]],b=m->geom_bodyid[c.geom[1]];
                if(a>b){int t=b;b=a;a=t;}
                if(a>1 || b<=1) continue;
                double f[6];
                mj_contactForce(m,d,j,f);
                int idx=0;
                while(idx<5 && b+35>ids[4*(idx+1)]) idx++;
                contacts[6*a+idx]+=f[0];
            }
            contacts+=12;
        }
    }
}
