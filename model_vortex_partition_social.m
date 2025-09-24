clear all;
path2=[ '../Turbulence/Basics'];
addpath(genpath(path2));
path3=[ '../Turbulence/SC_longrange'];
addpath(genpath(path3));

xx=1; %jobnumber 1:49
SUBJECTS=1+(xx-1)*20:xx*20;

Task=1; %social=1 emotion=0 language=2

if Task==1
    %SOCIAL
    % tom cond1
    tw1=[11:43 63:95 169:201];
    %
    % rnd
    tw2=[116:148 222:254];
end

if Task==0
    %EMOTION
    %fear
    tw1=[44:69 103:128 161:186]; 

    %neutral
    tw2=[15:40 73:98 132:157];
end

if Task==2
    load('hcp1003ordered_LANGUAGE_LR_dbs80.mat');
    %LANG
    %math
    ntw1=8;
    tw1(1,:)=[44:62];
    tw1(2,:)=[64:82];
    tw1(3,:)=[124:142];
    tw1(4,:)=[144:162]; 
    tw1(5,:)=[204:222]; 
    tw1(6,:)=[225:243]; 
    tw1(7,:)=[245:263]; 
    tw1(8,:)=[309:327]; 

    %story
    ntw2=4;
    tw2(1,:)=[2:40];
    tw2(2,:)=[84:122];
    tw2(3,:)=[165:203];
    tw2(4,:)=[266:304];
end

load ('schaefer1000to100.mat');
partitiondef=schaefer1000to100;
NP=100;

NSUB=989;
NSIM=50;
N=1000;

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

%%
%% Frequencies from rest

load (['hcp_REST1_LR_schaefer1000.mat']);
for sub=1:NSUB
    sub
    clear signal_filt Phases;
    ts=subject{sub}.schaeferts;
    for seed=1:N
        ts(seed,:)=detrend(ts(seed,:)-nanmean(ts(seed,:)));
        if sum(isnan(ts(seed,:)))==0
            signal_filt(seed,:)=filtfilt(bfilt,afilt,ts(seed,:));
        end
    end

    % Define Partition
    ts=signal_filt(:,50:end-50);

    for i=1:NP
        boldpart(i,:)=nanmean(ts(partition{i},:));
    end

    ts=boldpart;
    [Ns, Tmaxred]=size(ts);
    TT=Tmaxred;
    Ts = TT*TR;
    freq = (0:TT/2-1)/Ts;
    for seed=1:NP
        pw = abs(fft(ts(seed,:)));
        PowSpect(:,seed,sub) = pw(1:floor(TT/2)).^2/(TT/TR);
    end
end

Power_Areas=squeeze(mean(PowSpect,3));
for seed=1:NP
    Power_Areas(:,seed)=gaussfilt(freq,Power_Areas(:,seed)',0.01);
end

[maxpowdata,index]=max(Power_Areas);
f_diff = freq(index);
for i=1:NP
    if f_diff(i)<0.02
        f_diff(i)=f_diffnat(i-1);
    end
    if f_diff(i)>0.03
        f_diff(i)=f_diffnat(i-1);
    end
end

%% task1
if Task==1
    load (['hcp_SOCIAL_LR_schaefer1000.mat']);
elseif Task==0
    load (['hcp_EMOTION_LR_schaefer1000.mat']);
elseif Task==2
    load (['hcp_LANGUAGE_LR_schaefer1000.mat']);
end

for sub=SUBJECTS
    sub
    clear signal_filt Phases;
    ts=subject{sub}.schaeferts;
    for seed=1:N
        ts(seed,:)=detrend(ts(seed,:)-nanmean(ts(seed,:)));
        if sum(isnan(ts(seed,:)))==0
            signal_filt(seed,:)=filtfilt(bfilt,afilt,ts(seed,:));
            Xanalytic = hilbert(demean(signal_filt(seed,:)));
            Phases(seed,:) = angle(Xanalytic);
        end
    end
    Tmax=size(ts,2);
    if tw1(end)<=Tmax
        ts=signal_filt(:,tw1);
        Phases=Phases(:,tw1);
    else
        ts=signal_filt(:,tw1(find(tw1<=Tmax)));
        Phases=Phases(:,tw1(find(tw1<=Tmax)));
    end

    % Define Partition

    for i=1:NP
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
    FCvortex_emp_sub_task1(sub,:,:)=fcaux;
    Vorticity_abs2(sub,:,:)=Vorticity_abs;
    Vorticity_ang2(sub,:,:)=Vorticity_ang;
end

Vorticitymap_abs_emp_task1=squeeze(mean(Vorticity_abs2));
Vorticitymap_ang_emp_task1=squeeze(mean(Vorticity_ang2));
FCvortex_emp_task1=squeeze(mean(FCvortex_emp_sub_task1));
Turbu_emp_task1=squeeze(mean(Turbulence_emp_sub));

%%%

dt=0.1*TR/2;
sig=0.01;
dsig = sqrt(dt)*sig;
omega = 2*pi*f_diff';

%% Optimization Partition SL Model

delta=0.001;

%%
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
    fittFCvortex_red_eff1(iter)=(mean((FCvortex_emp_task1(IsubdiagNP)-FCvortexsim(IsubdiagNP)).^2));
    corrFCvortex_red_eff1(iter)=corr2(FCvortex_emp_task1(IsubdiagNP),FCvortexsim(IsubdiagNP));

    for i=1:NP
        for j=1:NP
            if C(i,j)>0.001 || abs(j-i)==NP/2
                Ceff(i,j)=Ceff(i,j)+0.01*(FCvortex_emp_task1(i,j)-FCvortexsim(i,j));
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

Ceff_task1=Ceff;

%%% task2

for sub=1:SUBJECTS
    sub
    clear signal_filt Phases;
    ts=subject{sub}.schaeferts;
    for seed=1:N
        ts(seed,:)=detrend(ts(seed,:)-nanmean(ts(seed,:)));
        if sum(isnan(ts(seed,:)))==0
            signal_filt(seed,:)=filtfilt(bfilt,afilt,ts(seed,:));
            Xanalytic = hilbert(demean(signal_filt(seed,:)));
            Phases(seed,:) = angle(Xanalytic);
        end
    end
    Tmax=size(ts,2);
    if tw2(end)<=Tmax
        ts=signal_filt(:,tw2);
        Phases=Phases(:,tw2);
    else
        ts=signal_filt(:,tw2(find(tw2<=Tmax)));
        Phases=Phases(:,tw2(find(tw2<=Tmax)));
    end

    % Define Partition

    for i=1:NP
        Vorticity_abs(i,:)=abs(sum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
        Vorticity_ang(i,:)=angle(sum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
        Zemp(i,:)=sum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i});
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
    FCvortex_emp_sub_task2(sub,:,:)=fcaux;
    Vorticity_abs2(sub,:,:)=Vorticity_abs;
    Vorticity_ang2(sub,:,:)=Vorticity_ang;
end

Vorticitymap_abs_emp_task2=squeeze(mean(Vorticity_abs2));
Vorticitymap_ang_emp_task2=squeeze(mean(Vorticity_ang2));
FCvortex_emp_task2=squeeze(mean(FCvortex_emp_sub_task2));
Turbu_emp_task2=squeeze(mean(Turbulence_emp_sub));

%%%

dt=0.1*TR/2;
sig=0.01;
dsig = sqrt(dt)*sig;
omega = 2*pi*f_diff';

%% Optimization Partition SL Model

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
    fittFCvortex_red_eff2(iter)=(mean((FCvortex_emp_task2(IsubdiagNP)-FCvortexsim(IsubdiagNP)).^2));
    corrFCvortex_red_eff2(iter)=corr2(FCvortex_emp_task2(IsubdiagNP),FCvortexsim(IsubdiagNP));

    for i=1:NP
        for j=1:NP
            if C(i,j)>0.001 || abs(j-i)==NP/2
                Ceff(i,j)=Ceff(i,j)+0.01*(FCvortex_emp_task2(i,j)-FCvortexsim(i,j));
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

Ceff_task2=Ceff;


if Task==1
    save model_vortex_partition_social.mat Ceff_task1 Ceff_task2  ...
        fittFCvortex_red_eff1 fittFCvortex_red_eff2 ...
        corrFCvortex_red_eff1 corrFCvortex_red_eff2 ...
        Turbu_emp_task1 Turbu_emp_task2 ...
        FCvortex_emp_task1 FCvortex_emp_task2 ...
        Vorticitymap_abs_emp_task1 Vorticitymap_abs_emp_task2 ...
        Vorticitymap_ang_emp_task1 Vorticitymap_ang_emp_task2;
elseif Task==0
    save model_vortex_partition_emotion.mat Ceff_task1 Ceff_task2  ...
        fittFCvortex_red_eff1 fittFCvortex_red_eff2 ...
        corrFCvortex_red_eff1 corrFCvortex_red_eff2 ...
        Turbu_emp_task1 Turbu_emp_task2 ...
        FCvortex_emp_task1 FCvortex_emp_task2 ...
        Vorticitymap_abs_emp_task1 Vorticitymap_abs_emp_task2 ...
        Vorticitymap_ang_emp_task1 Vorticitymap_ang_emp_task2;
elseif Task==2
    save model_vortex_partition_language.mat Ceff_task1 Ceff_task2  ...
        fittFCvortex_red_eff1 fittFCvortex_red_eff2 ...
        corrFCvortex_red_eff1 corrFCvortex_red_eff2 ...
        Turbu_emp_task1 Turbu_emp_task2 ...
        FCvortex_emp_task1 FCvortex_emp_task2 ...
        Vorticitymap_abs_emp_task1 Vorticitymap_abs_emp_task2 ...
        Vorticitymap_ang_emp_task1 Vorticitymap_ang_emp_task2;
end
