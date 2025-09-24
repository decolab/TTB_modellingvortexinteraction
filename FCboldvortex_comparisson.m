clear all;
path2=[ '../../Turbulence/Basics'];
addpath(genpath(path2));
path3=[ '../../Turbulence/SC_longrange'];
addpath(genpath(path3));

%%%  REST
%%%
load (['hcp_REST1_LR_schaefer1000.mat']);
load ('schaefer1000to100.mat');
partitiondef=schaefer1000to100;
NP=100;
NSUB=989;
N=1000;
Tmax=1200;
IsubdiagNP = find(tril(ones(NP),-1));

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
for sub=1:NSUB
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
    ts=signal_filt(:,100:end-100);
    Phases=Phases(:,100:end-100);
    for i=1:NP
        boldpart(i,:)=nanmean(ts(partition{i},:));
        Vorticity_abs(i,:)=abs(sum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
        Vorticity_ang(i,:)=angle(sum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
    end
    for i=1:NP
        for j=1:NP
            fcaux(i,j)=mean((Vorticity_abs(i,:)-mean(Vorticity_abs(i,:))) ...
                .*(Vorticity_abs(j,:)-mean(Vorticity_abs(j,:))) ...
                .*cos(Vorticity_ang(i,:)-Vorticity_ang(j,:))) ...
                /std(Vorticity_abs(i,:))/std(Vorticity_abs(j,:));
        end
    end
    FCvortex_emp_sub_r(sub,:,:)=corrcoef(Vorticity_abs');%%fcaux;
    FCbold_emp_sub_r(sub,:,:)=corrcoef(boldpart');
end
FCbold_r=squeeze(mean(FCbold_emp_sub_r));
FCvortex_r=squeeze(mean(FCvortex_emp_sub_r));

%%%
load (['hcp_SOCIAL_LR_schaefer1000.mat']);


for sub=1:NSUB
    sub
    clear signal_filt Phases boldpart Vorticity_abs Vorticity_ang;
    ts=subject{sub}.schaeferts;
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
    for i=1:NP
        boldpart(i,:)=nanmean(ts(partition{i},:));
        Vorticity_abs(i,:)=abs(sum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
        Vorticity_ang(i,:)=angle(sum(complex(cos(Phases(partition{i},:)),sin(Phases(partition{i},:))))/length(partition{i}));
    end
    for i=1:NP
        for j=1:NP
            fcaux(i,j)=mean((Vorticity_abs(i,:)-mean(Vorticity_abs(i,:))) ...
                .*(Vorticity_abs(j,:)-mean(Vorticity_abs(j,:))) ...
                .*cos(Vorticity_ang(i,:)-Vorticity_ang(j,:))) ...
                /std(Vorticity_abs(i,:))/std(Vorticity_abs(j,:));
        end
    end
    FCvortex_emp_sub_s(sub,:,:)=corrcoef(Vorticity_abs');%%fcaux;
    FCbold_emp_sub_s(sub,:,:)=corrcoef(boldpart');
end
FCbold_s=squeeze(mean(FCbold_emp_sub_s));
FCvortex_s=squeeze(mean(FCvortex_emp_sub_s));

%%%

load COG_schaefer100.mat;
dist=cog;
for i=1:100
    for j=1:100
        rr(i,j)=norm(dist(i,:)-dist(j,:));
    end
end

NR=400;
range=max(max(rr));
delta=range/NR;

for i=1:NR
    xrange(i)=delta/2+delta*(i-1);
end

numind=zeros(1,NR);
fcb=zeros(1,NR);
fcv=zeros(1,NR);
for i=1:100
    for j=1:100
        r=rr(i,j);
        index=floor(r/delta)+1;
        if index==NR+1
            index=NR;
        end
        mcc=FCbold_r(i,j)
        if ~isnan(mcc)
            fcb(index)=fcb(index)+mcc;
            numind(index)=numind(index)+1;
        end
        mcc=FCvortex_r(i,j)
        if ~isnan(mcc)
            fcv(index)=fcv(index)+mcc;
            numind(index)=numind(index)+1;
        end
    end
end

fcb=fcb./numind;
fcv=fcv./numind;

figure
plot(log(xrange(2:end)),log(fcb(2:end)),'xk');
hold on;
plot(log(xrange(2:end)),log(fcv(2:end)),'*r');

%%%

load COG_schaefer100.mat;
dist=cog;
for i=1:100
    for j=1:100
        rr(i,j)=norm(dist(i,:)-dist(j,:));
    end
end

NR=400;
range=max(max(rr));
delta=range/NR;

for i=1:NR
    xrange(i)=delta/2+delta*(i-1);
end

numind=zeros(1,NR);
fcb=zeros(1,NR);
fcv=zeros(1,NR);
for i=1:100
    for j=1:100
        r=rr(i,j);
        index=floor(r/delta)+1;
        if index==NR+1
            index=NR;
        end
        mcc=FCbold_s(i,j)
        if ~isnan(mcc)
            fcb(index)=fcb(index)+mcc;
            numind(index)=numind(index)+1;
        end
        mcc=FCvortex_s(i,j)
        if ~isnan(mcc)
            fcv(index)=fcv(index)+mcc;
            numind(index)=numind(index)+1;
        end
    end
end

fcb=fcb./numind;
fcv=fcv./numind;

figure
plot(log(xrange(2:end)),log(fcb(2:end)),'xk');
hold on;
plot(log(xrange(2:end)),log(fcv(2:end)),'*r');

