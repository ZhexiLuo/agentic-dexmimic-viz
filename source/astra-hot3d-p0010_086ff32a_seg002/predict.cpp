#include <mujoco/mujoco.h>
#include <cmath>
#include <algorithm>

static double square(double x) {return x*x;}
static double penalty(double x) {return square(std::max(0., x-.68));}

extern "C" void predict(const mjModel *m, mjData *d, int count, int horizon, const double *state,
                        const double *commands, const double *goal, const int *ids,
                        double *scores, double *record, int start) {
    for(int i=0; i<count; ++i) {
        mju_copy(d->qpos,state,m->nq);
        mju_copy(d->qvel,state+m->nq,m->nv);
        mju_zero(d->qacc_warmstart,m->nv);
        double loss=0;
        for(int t=0; t<horizon; ++t) {
            const double *cmd=commands+(i*horizon+t)*58;
            for(int hand=0;hand<2;++hand) {
                const double *x=d->qpos+7+hand*29;
                const double *v=d->qvel+6+hand*28;
                double *force=d->qfrc_applied+6+hand*28;
                mju_subQuat(force+3,cmd+3,x+3);
                for(int j=0;j<3;++j) {
                    force[j]=300*(cmd[j]-x[j])-62.42*v[j];
                    force[j+3]=20*force[j+3]-4.07*v[j+3];
                }
                mju_copy(d->ctrl+22*hand,cmd+7,22);
                cmd+=29;
            }
            mj_step(m,d);
            if(record) {
                mju_copy(record,d->qpos,m->nq);
                mju_copy(record+m->nq,d->qvel,m->nv);
                record+=m->nq+m->nv;
            }
            if(!goal || (t+1)%10!=0) continue;
            const double *ref=goal+(t/10)*133;
            double rot[3];
            mju_subQuat(rot,ref+3,d->qpos+3);
            double p=mju_dist3(d->qpos,ref)/.05;
            double r=mju_norm3(rot)/.5236;
            double cost=1.5*square(p)+1.1*square(r)+6*(penalty(p)+penalty(r));
            mj_kinematics(m,d);
            int frame=start+t/10+1;
            if (start>=180 && frame>=184 && frame<=205) {
                double weight=std::min(1.,(frame-183.)/5.);
                double points[][3]={{.032,.010,.012},{-.052,.010,.025},{-.052,.010,.001}};
                for(int j=0;j<3;++j){
                    double center[3],tmp[3];
                    mju_scl3(center,d->xpos+3*ids[4+4*j],.68);
                    mju_addToScl3(center,d->xpos+3*ids[3+4*j],.32);
                    mju_subFrom3(center,d->qpos);
                    mju_mulMatTVec3(tmp,d->xmat+9,center);
                    cost+=weight*.65*square(mju_dist3(tmp,points[j])/.025);
                }
            }
            if (start>=196 && frame>=201 && frame<=225) {
                double weight=std::min(1.,(frame-200.)/5.);
                double points[][3]={{-.010,-.010,.028},{-.024,.028,.025},{.004,.028,.028}};
                for(int j=0;j<3;++j){
                    double center[3],tmp[3];
                    mju_scl3(center,d->xpos+3*ids[25+4*j],.68);
                    mju_addToScl3(center,d->xpos+3*ids[24+4*j],.32);
                    mju_subFrom3(center,d->qpos);
                    mju_mulMatTVec3(tmp,d->xmat+9,center);
                    cost+=weight*.55*square(mju_dist3(tmp,points[j])/.025);
                }
            }
            for(int hand=0;hand<2;++hand) {
                double pts=0,tips=0;
                for(int j=0;j<21;++j) {
                    double dist=mju_dist3(d->xpos+3*ids[21*hand+j],ref+7+63*hand+3*j);
                    pts+=dist;
                    if(j && j%4==0) tips+=dist;
                }
                pts/=.84; tips/=.15;
                cost+=.14*square(pts)+.14*square(tips)+6*(penalty(pts)+penalty(tips));
            }
            loss+=cost*(1.+.5*t/horizon);
        }
        scores[i]=loss;
    }
}
