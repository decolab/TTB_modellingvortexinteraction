#!/bin/bash
#SBATCH --job-name=Partition
#SBATCH --mail-type=END
#SBATCH --mail-user=
#SBATCH --mem-per-cpu=10G
#SBATCH --cpus-per-task=2
#SBATCH --array=1-49
#SBATCH --output=Partition%A_%a.out
#SBATCH --error=Partition%A_%a.err

#Load Matlab 2017a module
ml MATLAB

matlab -nojvm -nodisplay<<-EOF

s=str2num(getenv('SLURM_ARRAY_TASK_ID'))

path2=[ '../TRANSFER-CNS-CLUSTER'];
addpath(genpath(path2));

SUBJECTS=1+(s-1)*20:s*20;

%%%  REST
%%%

load (['hcp_REST1_LR_schaefer1000.mat']);

load ('schaefer1000to100.mat');
partitiondef=schaefer1000to100;
NP=100;

NSUB=989;
NSIM=50;
N=1000;
Tmax=274;

G=0.1;

IsubdiagNP = find(tril(ones(NP),-1));


load SC_schaefer100_17Networks_32fold_groupconnectome_2mm_symm.mat;
C=SC;
C=C-diag(diag(C));
C=C/max(max(C));

for i=1:NP
    partition{i}=find(partitiondef==i);
end

%%
% Parameters of the data
TR=0.72;  % Repetition Time (seconds)
% Bandpass filter settings
fnq=1/(2*TR);                 % Nyquist frequency
flp = 0.008;                    % lowpass frequency of filter (Hz)
fhi = 0.08;                    % highpass
Wn=[flp/fnq fhi/fnq];         % butterworth bandpass non-dimensional frequency
k=2;                          % 2nd order butterworth filter
[bfilt,afilt]=butter(k,Wn);   % construct the filter

%

for sub=SUBJECTS
    sub
    clear signal_filt Phases;
    ts=subject{sub}.schaeferts;
    ts=ts(:,1:Tmax);
    for seed=1:N
        ts(seed,:)=detrend(ts(seed,:)-nanmean(ts(seed,:)));
        if sum(isnan(ts(seed,:)))==0
            signal_filt(seed,:)=filtfilt(bfilt,afilt,ts(seed,:));
            Xanalytic = hilbert(demean(signal_filt(seed,:)));
            Phases(seed,:) = angle(Xanalytic);
        end
    end
    ts=signal_filt(:,10:end-10);
    Phases=Phases(:,10:end-10);

    % Define Partition

    for i=1:NP
        boldpart(i,:)=nanmean(ts(partition{i},:));
        Vorticity_abs(i,:)=abs(sum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
        Vorticity_ang(i,:)=angle(sum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
    end

    zvor=Vorticity_abs';
    zvor=zscore(zvor);
    clear edges;
    for t=1:size(zvor,1)
        fcd=zvor(t,:)'*zvor(t,:);
        edges(:,t)=fcd(IsubdiagNP)';
    end
    Turbulence_emp_sub(sub)=std(edges(:));

    for i=1:NP
        for j=1:NP
            fcaux(i,j)=mean((Vorticity_abs(i,:)-mean(Vorticity_abs(i,:))) ...
                .*(Vorticity_abs(j,:)-mean(Vorticity_abs(j,:))) ...
                .*cos(Vorticity_ang(i,:)-Vorticity_ang(j,:))) ...
                /std(Vorticity_abs(i,:))/std(Vorticity_abs(j,:));
        end
    end
    FCvortex_emp_sub(sub,:,:)=fcaux;
    %%%

    ts=boldpart;
    Tm=size(ts,2);
    [Ns, Tmaxred]=size(ts);
    TT=Tmaxred;
    Ts = TT*TR;
    freq = (0:TT/2-1)/Ts;
    for seed=1:NP
        pw = abs(fft(ts(seed,:)));
        PowSpect(:,seed,sub) = pw(1:floor(TT/2)).^2/(TT/TR);
    end
    Vorticity_abs2(sub,:,:)=Vorticity_abs;
    Vorticity_ang2(sub,:,:)=Vorticity_ang;
end

Vorticitymap_abs_emp_rest=squeeze(mean(Vorticity_abs2));
Vorticitymap_ang_emp_rest=squeeze(mean(Vorticity_ang2));
FCvortex_emp_rest=squeeze(mean(FCvortex_emp_sub));
Turbu_emp_rest=squeeze(mean(Turbulence_emp_sub));

% HOPF parameters Vortex space

Power_Areas=squeeze(mean(PowSpect,3));
for seed=1:NP
    Power_Areas(:,seed)=gaussfilt(freq,Power_Areas(:,seed)',0.01);
end

[maxpowdata,index]=max(Power_Areas);
f_diff = freq(index);

%%%

dt=0.1*TR/2;
sig=0.01;
dsig = sqrt(dt)*sig;
omega = 2*pi*f_diff';

%% Optimization Partition SL Model

delta=0.001;


Ceff=C;
for iter=1:1000
    iternum=iter
    wC = G*Ceff;
    BB=-sum(wC,2);
    for sub=1:NSIM
        xs=zeros(Tmax,NP);
        ys=zeros(Tmax,NP);
        zx = 0.1*ones(NP,1); % --> x = z(:,1), y = z(:,2)
        zy = 0.1*ones(NP,1); % --> x = z(:,1), y = z(:,2)
        nn=0;
        % discard first 1000 time steps
        for t=0:dt:1000
            sumaX=sum(wC.*(repmat(zx',NP,1).*repmat((1-(zx.*zx-zy.*zy)),1,NP)-2*repmat(zy',NP,1).*repmat(zx.*zy,1,NP)),2);
            sumaY=sum(wC.*(repmat(zy',NP,1).*repmat((1+(zx.*zx-zy.*zy)),1,NP)-2*repmat(zx',NP,1).*repmat(zx.*zy,1,NP)),2);
            zx = zx + dt*(-omega.*zy+(BB-delta).*zx-BB.*zx.*(zx.*zx+zy.*zy)+sumaX) + dsig*randn(NP,1);
            zy = zy + dt*(omega.*zx+(BB-delta).*zy-BB.*zy.*(zx.*zx+zy.*zy)+sumaY) + dsig*randn(NP,1);
        end
        % actual modeling (x=BOLD signal (Interpretation), y some other oscillation)
        for t=0:dt:((Tmax-1)*TR)
            sumaX=sum(wC.*(repmat(zx',NP,1).*repmat((1-(zx.*zx-zy.*zy)),1,NP)-2*repmat(zy',NP,1).*repmat(zx.*zy,1,NP)),2);
            sumaY=sum(wC.*(repmat(zy',NP,1).*repmat((1+(zx.*zx-zy.*zy)),1,NP)-2*repmat(zx',NP,1).*repmat(zx.*zy,1,NP)),2);
            zx = zx + dt*(-omega.*zy+(BB-delta).*zx-BB.*zx.*(zx.*zx+zy.*zy)+sumaX) + dsig*randn(NP,1);
            zy = zy + dt*(omega.*zx+(BB-delta).*zy-BB.*zy.*(zx.*zx+zy.*zy)+sumaY) + dsig*randn(NP,1);
            if abs(mod(t,TR))<0.01
                nn=nn+1;
                xs(nn,:)=zx';
                ys(nn,:)=zy';
            end
        end
        %%%%
        BOLD=xs';
        ts=BOLD(:,10:end-10);
        %%%%
        simrealZ=xs';
        simimgZ=ys';
        Zsim=complex(simrealZ,simimgZ);
        Vorticity_simNP_abs=abs(Zsim);
        Vorticity_simNP_ang=angle(Zsim);

        for i=1:NP
            for j=1:NP
                fcaux(i,j)=mean((Vorticity_simNP_abs(i,:)-mean(Vorticity_simNP_abs(i,:))) ...
                    .*(Vorticity_simNP_abs(j,:)-mean(Vorticity_simNP_abs(j,:))) ...
                    .*cos(Vorticity_simNP_ang(i,:)-Vorticity_simNP_ang(j,:))) ...
                    /std(Vorticity_simNP_abs(i,:))/std(Vorticity_simNP_abs(j,:));
            end
        end
        FCvortexsim2(sub,:,:)=fcaux;
    end
    FCvortexsim=squeeze(mean(FCvortexsim2));
    fittFCvortex_red_eff1(iter)=(mean((FCvortex_emp_rest(IsubdiagNP)-FCvortexsim(IsubdiagNP)).^2));
    corrFCvortex_red_eff1(iter)=corr2(FCvortex_emp_rest(IsubdiagNP),FCvortexsim(IsubdiagNP));

    for i=1:NP
        for j=1:NP
            if C(i,j)>0.001 || abs(j-i)==NP/2
                Ceff(i,j)=Ceff(i,j)+0.01*(FCvortex_emp_rest(i,j)-FCvortexsim(i,j));
            else
                Ceff(i,j)=C(i,j);
            end
            if i==j
                Ceff(i,j)=0;
            end
            if Ceff(i,j)<0
                Ceff(i,j)=0;
            end
        end
    end
    Ceff=Ceff/max(max(Ceff));
end

Ceff_rest=Ceff;

%%% TASK
%%%

load (['hcp_SOCIAL_LR_schaefer1000.mat']);

load ('schaefer1000to100.mat');
partitiondef=schaefer1000to100;


%%
% Parameters of the data
TR=0.72;  % Repetition Time (seconds)
% Bandpass filter settings
fnq=1/(2*TR);                 % Nyquist frequency
flp = 0.008;                    % lowpass frequency of filter (Hz)
fhi = 0.08;                    % highpass
Wn=[flp/fnq fhi/fnq];         % butterworth bandpass non-dimensional frequency
k=2;                          % 2nd order butterworth filter
[bfilt,afilt]=butter(k,Wn);   % construct the filter

%

for sub=SUBJECTS
    sub
    clear signal_filt Phases;
    ts=subject{sub}.schaeferts;
    ts=ts(:,1:Tmax);
    for seed=1:N
        ts(seed,:)=detrend(ts(seed,:)-nanmean(ts(seed,:)));
        if sum(isnan(ts(seed,:)))==0
            signal_filt(seed,:)=filtfilt(bfilt,afilt,ts(seed,:));
            Xanalytic = hilbert(demean(signal_filt(seed,:)));
            Phases(seed,:) = angle(Xanalytic);
        end
    end
    ts=ts(:,10:end-10);
    Phases=Phases(:,10:end-10);

    % Define Partition

    for i=1:NP
        boldpart(i,:)=nanmean(ts(partition{i},:));
        Vorticity_abs(i,:)=abs(sum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
        Vorticity_ang(i,:)=angle(sum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
    end

    zvor=Vorticity_abs';
    zvor=zscore(zvor);
    clear edges;
    for t=1:size(zvor,1)
        fcd=zvor(t,:)'*zvor(t,:);
        edges(:,t)=fcd(IsubdiagNP)';
    end
    Turbulence_emp_sub(sub)=std(edges(:));

    for i=1:NP
        for j=1:NP
            fcaux(i,j)=mean((Vorticity_abs(i,:)-mean(Vorticity_abs(i,:))) ...
                .*(Vorticity_abs(j,:)-mean(Vorticity_abs(j,:))) ...
                .*cos(Vorticity_ang(i,:)-Vorticity_ang(j,:))) ...
                /std(Vorticity_abs(i,:))/std(Vorticity_abs(j,:));
        end
    end
    FCvortex_emp_sub(sub,:,:)=fcaux;
    Vorticity_abs2(sub,:,:)=Vorticity_abs;
    Vorticity_ang2(sub,:,:)=Vorticity_ang;
end

Vorticitymap_abs_emp_social=squeeze(mean(Vorticity_abs2));
Vorticitymap_ang_emp_social=squeeze(mean(Vorticity_ang2));
FCvortex_emp_social=squeeze(mean(FCvortex_emp_sub));
Turbu_emp_social=squeeze(mean(Turbulence_emp_sub));

%%%

dt=0.1*TR/2;
sig=0.01;
dsig = sqrt(dt)*sig;
omega = 2*pi*f_diff';

%% Optimization Partition SL Model

delta=0.001;

Ceff=C;
for iter=1:1000
    iternum2=iter
    wC = G*Ceff;
    BB=-sum(wC,2);
    for sub=1:NSIM
        xs=zeros(Tmax,NP);
        ys=zeros(Tmax,NP);
        zx = 0.1*ones(NP,1); % --> x = z(:,1), y = z(:,2)
        zy = 0.1*ones(NP,1); % --> x = z(:,1), y = z(:,2)
        nn=0;
        % discard first 1000 time steps
        for t=0:dt:1000
            sumaX=sum(wC.*(repmat(zx',NP,1).*repmat((1-(zx.*zx-zy.*zy)),1,NP)-2*repmat(zy',NP,1).*repmat(zx.*zy,1,NP)),2);
            sumaY=sum(wC.*(repmat(zy',NP,1).*repmat((1+(zx.*zx-zy.*zy)),1,NP)-2*repmat(zx',NP,1).*repmat(zx.*zy,1,NP)),2);
            zx = zx + dt*(-omega.*zy+(BB-delta).*zx-BB.*zx.*(zx.*zx+zy.*zy)+sumaX) + dsig*randn(NP,1);
            zy = zy + dt*(omega.*zx+(BB-delta).*zy-BB.*zy.*(zx.*zx+zy.*zy)+sumaY) + dsig*randn(NP,1);
        end
        % actual modeling (x=BOLD signal (Interpretation), y some other oscillation)
        for t=0:dt:((Tmax-1)*TR)
            sumaX=sum(wC.*(repmat(zx',NP,1).*repmat((1-(zx.*zx-zy.*zy)),1,NP)-2*repmat(zy',NP,1).*repmat(zx.*zy,1,NP)),2);
            sumaY=sum(wC.*(repmat(zy',NP,1).*repmat((1+(zx.*zx-zy.*zy)),1,NP)-2*repmat(zx',NP,1).*repmat(zx.*zy,1,NP)),2);
            zx = zx + dt*(-omega.*zy+(BB-delta).*zx-BB.*zx.*(zx.*zx+zy.*zy)+sumaX) + dsig*randn(NP,1);
            zy = zy + dt*(omega.*zx+(BB-delta).*zy-BB.*zy.*(zx.*zx+zy.*zy)+sumaY) + dsig*randn(NP,1);
            if abs(mod(t,TR))<0.01
                nn=nn+1;
                xs(nn,:)=zx';
                ys(nn,:)=zy';
            end
        end
        %%%%
        simrealZ=xs';
        simimgZ=ys';
        Zsim=complex(simrealZ,simimgZ);
        Vorticity_simNP_abs=abs(Zsim);
        Vorticity_simNP_ang=angle(Zsim);

        for i=1:NP
            for j=1:NP
                fcaux(i,j)=mean((Vorticity_simNP_abs(i,:)-mean(Vorticity_simNP_abs(i,:))) ...
                    .*(Vorticity_simNP_abs(j,:)-mean(Vorticity_simNP_abs(j,:))) ...
                    .*cos(Vorticity_simNP_ang(i,:)-Vorticity_simNP_ang(j,:))) ...
                    /std(Vorticity_simNP_abs(i,:))/std(Vorticity_simNP_abs(j,:));
            end
        end
        FCvortexsim2(sub,:,:)=fcaux;
    end
    FCvortexsim=squeeze(mean(FCvortexsim2));
    fittFCvortex_red_eff2(iter)=(mean((FCvortex_emp_social(IsubdiagNP)-FCvortexsim(IsubdiagNP)).^2));
    corrFCvortex_red_eff2(iter)=corr2(FCvortex_emp_social(IsubdiagNP),FCvortexsim(IsubdiagNP))

    for i=1:NP
        for j=1:NP
            if C(i,j)>0.001 || abs(j-i)==NP/2
                Ceff(i,j)=Ceff(i,j)+0.01*(FCvortex_emp_social(i,j)-FCvortexsim(i,j));
            else
                Ceff(i,j)=C(i,j);
            end
            if i==j
                Ceff(i,j)=0;
            end
            if Ceff(i,j)<0
                Ceff(i,j)=0;
            end
        end
    end
    Ceff=Ceff/max(max(Ceff));

end

Ceff_social=Ceff;
save(sprintf('Ceff_results_model_vortex_partition_rest_vs_social_%03d.mat',s), 'Ceff_rest', 'Ceff_social');

save(sprintf('results_model_vortex_partition_rest_vs_social_%03d.mat',s), 'Ceff_rest', 'Ceff_social',  ...
        'fittFCvortex_red_eff1' ,'fittFCvortex_red_eff2', ...
        'corrFCvortex_red_eff1', 'corrFCvortex_red_eff2', ...
        'Turbu_emp_rest', 'Turbu_emp_social', ...
        'FCvortex_emp_rest', 'FCvortex_emp_social', ...
        'Vorticitymap_abs_emp_rest', 'Vorticitymap_abs_emp_social', ...
        'Vorticitymap_ang_emp_rest', 'Vorticitymap_ang_emp_social');

exit(0);

EOF

