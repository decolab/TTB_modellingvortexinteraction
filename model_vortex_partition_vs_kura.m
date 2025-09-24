clear all;
path2=[ '../../Turbulence/Basics'];
addpath(genpath(path2));
path3=[ '../../Turbulence/SC_longrange'];
addpath(genpath(path3));

load (['hcp_REST1_LR_schaefer1000.mat']);

load ('schaefer1000to100.mat');
partitiondef=schaefer1000to100;
NP=100;

NSUB=989;
NSIM=20;
NREP=20;
NSIM2=10;
N=1000;
Tmax=1200;

IsubdiagNP = find(tril(ones(NP),-1));

load sc_schaefer_1000.mat;
C=sc_schaefer;
C=C-diag(diag(C));
C1000=C/max(max(C));

% load SC_schaefer100_7Networks_32fold_groupconnectome_2mm_symm.mat;
% C=mat;
% C=C-diag(diag(C));
% C100=C/max(max(C));


for i=1:NP
    partition{i}=find(partitiondef==i);
end

% for i=1:100
%     partition{i}=1+(i-1)*10:i*10;
% end

Ctot=C1000;
for i=1:NP
    for j=1:NP
        Caux=Ctot(partition{i},partition{j});
        CtotNP(i,j)=mean(Caux(:));
        if i==j
            CtotNP(i,j)=0;
        end
    end
end

C100=CtotNP/max(max(CtotNP));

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
Comb=nchoosek(1:N,2);
Nb=size(Comb);

for sub=1:NSUB
    sub
    clear signal_filt Phases;
    ts=subject{sub}.schaeferts;
    for seed=1:N
        ts(seed,:)=detrend(ts(seed,:)-nanmean(ts(seed,:)));
        if sum(isnan(ts(seed,:)))==0
            signal_filt(seed,:)=filtfilt(bfilt,afilt,ts(seed,:));
            Xanalytic = hilbert(demean(signal_filt(seed,:)));
            Phases(seed,:) = angle(Xanalytic);
        else
            Phases(seed,:) = 2*pi*rand(1,length(ts(seed,:)));
            signal_filt(seed,:)= ts(seed,:);
        end
    end
    ts=signal_filt(:,50:end-50);
    Phases=Phases(:,50:end-50);

    %     FCnatemp_sub(sub,:,:)=corrcoef(ts');

    %% PLV
    Ttot=size(Phases,2);
    PLVe=zeros(N,N);
    for ti=1:Ttot
        for k=1:Nb
            i=Comb(k,1);
            j=Comb(k,2);
            PLVe(i,j)=PLVe(i,j)+exp(1i*(Phases(i,ti)-Phases(j,ti)))/Ttot;
        end
    end
    FCnatemp_sub(sub,:,:)=abs(PLVe);
    %%

    %%%
    Tm=size(ts,2);
    [Ns, Tmaxred]=size(ts);
    TT=Tmaxred;
    Ts = TT*TR;
    freqnat = (0:TT/2-1)/Ts;
    for seed=1:N
        pw = abs(fft(ts(seed,:)));
        PowSpectnat(:,seed,sub) = pw(1:floor(TT/2)).^2/(TT/TR);
    end

    % Define Partition

    for i=1:NP
        boldpart(i,:)=nanmean(ts(partition{i},:));
        Vorticity_abs(i,:)=abs(nansum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
        Vorticity_ang(i,:)=angle(nansum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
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
end

Vorticitymap_emp=Vorticity_abs;
FCvortex_emp=squeeze(nanmean(FCvortex_emp_sub));
FCnat_emp=squeeze(nanmean(FCnatemp_sub));
FCnat_emp=FCnat_emp+FCnat_emp';
Turbu_emp=squeeze(nanmean(Turbulence_emp_sub));

% FCnat_emp(find(isnan(FCnat_emp)))=rand*0.001;

% HOPF native space

Power_Areasnat=squeeze(mean(PowSpectnat,3));
for seed=1:N
    Power_Areasnat(:,seed)=gaussfilt(freq,Power_Areasnat(:,seed)',0.01);
end

[maxpowdatanat,indexnat]=max(Power_Areasnat);
f_diffnat = freqnat(indexnat);

for i=1:N
    if f_diffnat(i)<0.02
        f_diffnat(i)=f_diffnat(i-1);
    end
    if f_diffnat(i)>0.03
        f_diffnat(i)=f_diffnat(i-1);
    end
end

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
Grange=0.:0.01:0.2;

delta=0.001;

nG=1;
for G=Grange
    G
    wC = G*C100;
    BB=-sum(wC,2);
    for rep=1:NREP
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
                if mod(t,TR)==0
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
        FCvortexsim=squeeze(nanmean(FCvortexsim2));
        fittFCvortex(rep)=(mean((FCvortex_emp(IsubdiagNP)-FCvortexsim(IsubdiagNP)).^2));
        corrFCvortex(rep)=corr2(FCvortex_emp(IsubdiagNP),FCvortexsim(IsubdiagNP));
        ssimFCvortex(rep)=ssim(FCvortex_emp,FCvortexsim);
    end
    fittFCvortexm(nG)=nanmean(fittFCvortex);
    fittFCvortexs(nG)=nanstd(fittFCvortex);
    corrFCvortexm(nG)=nanmean(corrFCvortex)
    corrFCvortexs(nG)=nanstd(corrFCvortex);
    ssimFCvortexm(nG)=nanmean(ssimFCvortex);
    ssimFCvortexs(nG)=nanstd(ssimFCvortex);
    nG=nG+1;
end

figure(1)
shadedErrorBar(Grange,fittFCvortexm,fittFCvortexs,'r',0.7);
figure(2)
shadedErrorBar(Grange,corrFCvortexm,corrFCvortexs,'b',0.7);
figure(3)
shadedErrorBar(Grange,ssimFCvortexm,ssimFCvortexs,'k',0.7);

[aux ind]=max(corrFCvortexm);
G=Grange(ind);

%% Final
clear FCvortexsim2;
wC = G*C100;
BB=-sum(wC,2);
for iter=1:100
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
            if mod(t,TR)==0
                nn=nn+1;
                xs(nn,:)=zx';
                ys(nn,:)=zy';
            end
        end
        %%%%
        BOLD=xs';
        %%%%
        simrealZ=xs';
        simimgZ=ys';
        Zsim=complex(simrealZ,simimgZ);
        Vorticity_simNP_abs=abs(Zsim);
        Vorticity_simNP_ang=angle(Zsim);

        zvor=Vorticity_simNP_abs';
        zvor=zscore(zvor);
        clear edges;
        for t=1:size(zvor,1)
            fcd=zvor(t,:)'*zvor(t,:);
            edges(:,t)=fcd(IsubdiagNP)';
        end
        Turbulence_red2(sub)=std(edges(:));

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
    FCvortexsim=squeeze(nanmean(FCvortexsim2));
    Turbulence_red(iter)=nanmean(Turbulence_red2);
    fittFCvortex_red(iter)=(mean((FCvortex_emp(IsubdiagNP)-FCvortexsim(IsubdiagNP)).^2));
    corrFCvortex_red(iter)=corr2(FCvortex_emp(IsubdiagNP),FCvortexsim(IsubdiagNP));
    FCvortex_red2(iter,:,:)=FCvortexsim;
    ssimFCvortex_red(iter)=ssim(FCvortex_emp,FCvortexsim);
end
Vorticitymap_red=Vorticity_simNP_abs;
FCvortex_red=squeeze(mean(FCvortex_red2));



%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
%%%  Kuramoto in 1000 native space
%%%

dt=0.1*TR/2;
sig=0.01;
dsig = sqrt(dt)*sig;
omega = 2*pi*f_diffnat';

%% Optimization Partition SL Model
Grange=0.:0.001:0.02;

IsubdiagN = find(triu(ones(N),-1));

nG=1;
for G=Grange
    G
    wC = G*C1000;
    for rep=1:NREP
        for sub=1:NSIM2
            xs=zeros(Tmax,N);
            ys=zeros(Tmax,N);
            theta = 2*pi*rand(N,1);
            nn=0;
            % discard first 1000 time steps
            for t=0:dt:1000
                rr=repmat(theta,1,N);
                thetadiffs=rr'-rr;
                thetanew = theta + dt*(omega+sum(wC.*sin(thetadiffs),2)) + dsig*randn(N,1);
                theta=mod(thetanew,2*pi);
            end
            % actual modeling (x=BOLD signal (Interpretation), y some other oscillation)
            for t=0:dt:((Tmax-1)*TR)
                rr=repmat(theta,1,N);
                thetadiffs=rr'-rr;
                thetanew = theta + dt*(omega+sum(wC.*sin(thetadiffs),2)) + dsig*randn(N,1);
                theta=mod(thetanew,2*pi);
                if mod(t,TR)==0
                    nn=nn+1;
                    Phasessim(:,nn)=theta;
                end
            end
            Ttot=size(Phasessim,2);
            PLVe=zeros(N,N);
            for ti=1:Ttot
                for k=1:Nb
                    i=Comb(k,1);
                    j=Comb(k,2);
                    PLVe(i,j)=PLVe(i,j)+exp(1i*(Phasessim(i,ti)-Phasessim(j,ti)))/Ttot;
                end
            end
            FCnatsim2(sub,:,:)=abs(PLVe);
        end
        FCnatsim=squeeze(nanmean(FCnatsim2));
        FCnatsim=FCnatsim+FCnatsim';
        fittFCnat(rep)=(nanmean((FCnat_emp(IsubdiagN)-FCnatsim(IsubdiagN)).^2));
        aux=corrcoef(FCnat_emp(IsubdiagN),FCnatsim(IsubdiagN),'rows','complete');
        corrFCnat(rep)=aux(2);
        ssimFCnat(rep)=ssim(FCnat_emp,FCnatsim);
    end
    fittFCnatm(nG)=nanmean(fittFCnat);
    corrFCnatm(nG)=nanmean(corrFCnat)
    ssimFCnatm(nG)=nanmean(ssimFCnat);
    fittFCnats(nG)=nanstd(fittFCnat);
    corrFCnats(nG)=nanstd(corrFCnat);
    ssimFCnats(nG)=nanstd(ssimFCnat);
    nG=nG+1;
end

figure(4)
shadedErrorBar(Grange,fittFCnatm,fittFCnats,'r',0.7);
figure(5)
shadedErrorBar(Grange,corrFCnatm,corrFCnats,'b',0.7);
figure(6)
shadedErrorBar(Grange,ssimFCnatm,ssimFCnats,'k',0.7);

[aux index]=max(corrFCnatm);
G=Grange(index);

%%

%% Final
clear FCvortexsim2;
wC = G*C1000;
BB=-sum(wC,2);
for iter=1:100
    for sub=1:NSIM
        xs=zeros(Tmax,N);
        ys=zeros(Tmax,N);
        theta = 2*pi*rand(N,1);
        nn=0;
        % discard first 1000 time steps
        for t=0:dt:1000
            rr=repmat(theta,1,N);
            thetadiffs=rr'-rr;
            thetanew = theta + dt*(omega+sum(wC.*sin(thetadiffs),2)) + dsig*randn(N,1);
            theta=mod(thetanew,2*pi);
        end
        % actual modeling (x=BOLD signal (Interpretation), y some other oscillation)
        for t=0:dt:((Tmax-1)*TR)
            rr=repmat(theta,1,N);
            thetadiffs=rr'-rr;
            thetanew = theta + dt*(omega+sum(wC.*sin(thetadiffs),2)) + dsig*randn(N,1);
            theta=mod(thetanew,2*pi);
            if mod(t,TR)==0
                nn=nn+1;
                xs(nn,:)=cos(theta)';
                ys(nn,:)=sin(theta)';
            end
        end

        %%%%
        xs=xs';
        ys=ys';

        for i=1:NP
            Vorticity_simNP_abs(i,:)=abs(sum(complex(xs(partition{i},:),ys(partition{i},:)))/length(partition{i}));
            Vorticity_simNP_ang(i,:)=angle(sum(complex(xs(partition{i},:),ys(partition{i},:)))/length(partition{i}));
        end

        zvor=Vorticity_simNP_abs';
        zvor=zscore(zvor);
        clear edges;
        for t=1:size(zvor,1)
            fcd=zvor(t,:)'*zvor(t,:);
            edges(:,t)=fcd(IsubdiagNP)';
        end
        Turbulence_nat2(sub)=std(edges(:));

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
    Turbulence_nat(iter)=nanmean(Turbulence_nat2);
    fittFCvortex_nat(iter)=(mean((FCvortex_emp(IsubdiagNP)-FCvortexsim(IsubdiagNP)).^2));
    corrFCvortex_nat(iter)=corr2(FCvortex_emp(IsubdiagNP),FCvortexsim(IsubdiagNP));
    FCvortex_nat2(iter,:,:)=FCvortexsim;
    ssimFCvortex_nat(iter)=ssim(FCvortex_emp,FCvortexsim);
end
Vorticitymap_nat=Vorticity_simNP_abs;
FCvortex_nat=squeeze(mean(FCvortex_nat2));


figure(7)
boxplot([fittFCvortex_red' fittFCvortex_nat']);
ranksum(fittFCvortex_red,fittFCvortex_nat)

figure(8)
boxplot([corrFCvortex_red' corrFCvortex_nat']);
ranksum(corrFCvortex_red,corrFCvortex_nat)

figure(9)
boxplot([ssimFCvortex_red' ssimFCvortex_nat']);
ranksum(ssimFCvortex_red,ssimFCvortex_nat)

figure(10)
boxplot([Turbulence_red' Turbulence_nat' Turbulence_emp_sub(1:100)']);
ranksum(Turbulence_red,Turbulence_nat)
ranksum(Turbulence_emp_sub(1:100),Turbulence_nat)
ranksum(Turbulence_red,Turbulence_emp_sub(1:100))

save results_partition_vs_kura.mat f_diff f_diffnat  ...
    Turbu_emp Turbulence_emp_sub FCnat_emp ...
    Turbulence_red Turbulence_nat ...
    fittFCvortex_red fittFCvortex_nat  ...
    corrFCvortex_red corrFCvortex_nat ...
    FCvortex_emp FCvortex_red FCvortex_nat ...
    Vorticitymap_emp Vorticitymap_red Vorticitymap_nat ...
    fittFCnatm fittFCnats corrFCnatm corrFCnats ssimFCnatm ssimFCnats ...
    fittFCvortexm fittFCvortexs corrFCvortexm corrFCvortexs ssimFCvortexm ssimFCvortexs ...
    ssimFCvortex_red ssimFCvortex_nat;
