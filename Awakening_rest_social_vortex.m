clear all
path2=[ '../../Nonequilibrium/'];
addpath(genpath(path2));
path3=[ '../../Tenet/TENET/'];
addpath(genpath(path3));
path4=[ '../../TaskReservoire/DataHCP100ordered'];
addpath(genpath(path4));
path5=[ '../TaskReservoire/DMF_Receptors'];
addpath(genpath(path5));
path6=[ '../../QuantumDiffMap/CHARM'];
addpath(genpath(path6));

global N Nnr Ceff FCemp FCsim neuroreceptormaps sigma f_diff Isubdiag;
load empirical_REST_schaefer116;

N=100;
indexN=1:N;

sigma=0.01;

load Receptors_final_weighted_Schaefer100.mat;
receptor_maps=receptor_maps';
z_map = zscore(receptor_maps,[],2);
exp_norm = 1./(1+exp(-((z_map-median(z_map,2))./std(z_map,[],2))));
neuroreceptormaps = (exp_norm-min(exp_norm,[],2))./(max(exp_norm,[],2)-min(exp_norm,[],2));
Nnr=size(neuroreceptormaps,1);


load FCv_b_restsocial.mat;

Isubdiag = find(tril(ones(N),-1));

%%%%%%
%% Compute optimal input 
load SC_schaefer100_17Networks_32fold_groupconnectome_2mm_symm.mat;
C=SC;
C=C(indexN,indexN);
C = C/max(max(C));
maskC=C>0;
C=C.*maskC;
C=C-diag(diag(C));

epsFC=0.0004;
maxC=0.2;

FCemp=FCvortex_r;

C=(C*maxC);
nn=1;
Cnew=C;
olderror=100000;
for iter=1:5000
    % Linear Hopf FC
    [FCsim,COVsim,COVsimtotal,A]=hopf_int(Cnew,f_diff,sigma);
    errorFC(iter)=mean(mean((FCemp-FCsim).^2));

    if mod(iter,100)<0.1
        errornow=mean(mean((FCemp-FCsim).^2));
        if  (olderror-errornow)/errornow<0.0001
            break;
        end
        if  olderror<errornow
            break;
        end
        olderror=errornow;
    end

    for i=1:N  %% learning
        for j=1:N
            if (C(i,j)>0 || abs(j-i)==N/2)
                Cnew(i,j)=Cnew(i,j)+epsFC*(FCemp(i,j)-FCsim(i,j));
                if Cnew(i,j)<0
                    Cnew(i,j)=0;
                end
            end
        end
    end
    Cnew = Cnew/max(max(Cnew))*maxC;
end
Ceff_rest_new=Cnew;


%% Compute  perturbability for each subject in Task
GBCemp_rest=mean(FCvortex_r-diag(diag(FCvortex_r)));
GBCemp_social=mean(FCvortex_s-diag(diag(FCvortex_s)));
Ceff=Ceff_rest_new;

FCemp=FCvortex_s;

FCsim=hopf_int_pert_sigma(Ceff,f_diff,sigma*ones(1,N));
GBCsim_rest=mean(FCsim-diag(diag(FCsim)));
fittinitial=corr2(GBCemp_social,GBCsim_rest)

nvars1=2+Nnr;
xinit1=[0.01 0.01 0.0*ones(1,Nnr)];
lb1=[0 0 -2*ones(1,Nnr)];
ub1=[0.04 0.04 2*ones(1,Nnr)];
initpop1=0.02*randn(100,nvars1)+repmat(xinit1,100,1);
options = optimoptions('particleswarm', 'InitialSwarmMatrix',initpop1,'Display', 'iter','MaxIterations',300);
[par,fval] = particleswarm(@FC_prediction_Hopf_Task,nvars1,lb1,ub1,options);
alpha=par(1);
alpha2=par(2);
beta=par(3:end);
sigmax=beta*neuroreceptormaps;
A=(alpha2-alpha)/(max(sigmax)-min(sigmax));
B=alpha-A*min(sigmax);
sigmax=sigmax*A+B;
pert=sigmax;
NRweights=beta;

GBCsim_social=mean(FCsim-diag(diag(FCsim)));
fittfinal=corr2(GBCemp_social,GBCsim_social)

figure
scatter(GBCemp_social,GBCsim_rest,'+b')
hold on;
scatter(GBCemp_social,GBCsim_social,'*r')

save results_awakening_vortex.mat pert NRweights fittinitial fittfinal GBCemp_social GBCemp_rest GBCsim_rest GBCsim_social;