function [fitting]=FC_prediction_Hopf_Task(param)
global N Nnr Ceff FCemp FCsim neuroreceptormaps sigma f_diff Isubdiag;

alpha=param(1);
alpha2=param(2);
beta=param(3:end);

sigmax=beta*neuroreceptormaps;
A=(alpha2-alpha)/(max(sigmax)-min(sigmax));
B=alpha-A*min(sigmax);
sigmax=sigmax*A+B;

FCsim=hopf_int_pert_sigma(Ceff,f_diff,sigmax);
GBCemp=mean(FCemp-diag(diag(FCemp)));
GBCsim=mean(FCsim-diag(diag(FCsim)));

rc   = corr2(GBCemp,GBCsim);
fitting = 1-rc;
