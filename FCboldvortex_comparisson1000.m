clear all;
load schaefercog.mat;
load (['hcp_REST1_LR_schaefer1000.mat']);

NSUB=989;
N=1000;
NR=400;
lambda=0.18;

% Parameters of the data
TR=0.72;  % Repetition Time (seconds)

% Bandpass filter settings
fnq=1/(2*TR);                 % Nyquist frequency
flp = 0.008;                    % lowpass frequency of filter (Hz)
fhi = 0.08;                    % highpass
Wn=[flp/fnq fhi/fnq];         % butterworth bandpass non-dimensional frequency
k=2;                          % 2nd order butterworth filter
[bfilt,afilt]=butter(k,Wn);   % construct the filter

for i=1:N
    for j=1:N
        rr(i,j)=norm(SchaeferCOG(i,:)-SchaeferCOG(j,:));
    end
end
range=max(max(rr));
delta=range/NR;

for i=1:NR
    xrange(i)=delta/2+delta*(i-1);
end

Cexp=zeros(N,N);
for i=1:N
    for j=1:N
        Cexp(i,j)=exp(-lambda*rr(i,j));
    end
    Cexp(i,i)=1;
end

%%%

for sub=1:NSUB
    sub
    clear signal_filt Phases;
    ts=subject{sub}.schaeferts;
    for seed=1:N
        ts(seed,:)=detrend(ts(seed,:)-mean(ts(seed,:)));
        if sum(isnan(ts(seed,:)))==0
            signal_filt(seed,:)=filtfilt(bfilt,afilt,ts(seed,:));
            Xanalytic = hilbert(demean(signal_filt(seed,:)));
            Phases(seed,:) = angle(Xanalytic);
        end
    end
    ts=signal_filt(:,100:end-100);
    Phases=Phases(:,100:end-100);
    Tmax=size(Phases,2);
    fce(sub,:,:)=corrcoef(ts');
    for i=1:N
        sumphases=nansum(repmat(Cexp(i,:)',1,Tmax).*complex(cos(Phases),sin(Phases)))/nansum(Cexp(i,:));
        vorticity(i,:)=abs(sumphases);
    end
    fce2(sub,:,:)=corrcoef(vorticity');
end
FCbold_r=squeeze(mean(fce));
FCvortex_r=squeeze(mean(fce2));

    
numind=zeros(1,NR);
fcb_r=zeros(1,NR);
fcv_r=zeros(1,NR);
for i=1:N
    for j=1:N
        r=rr(i,j);
        index=floor(r/delta)+1;
        if index==NR+1
            index=NR;
        end
        mcc=FCbold_r(i,j);
        if ~isnan(mcc)
            fcb_r(index)=fcb_r(index)+mcc;
            numind(index)=numind(index)+1;
        end
        mcc=FCvortex_r(i,j);
        if ~isnan(mcc)
            fcv_r(index)=fcv_r(index)+mcc;
            numind(index)=numind(index)+1;
        end
    end
end

fcb_r=fcb_r./numind;
fcv_r=fcv_r./numind;

figure(1)
plot(log(xrange(2:end)),log(fcb_r(2:end)),'+k');
hold on;
plot(log(xrange(2:end)),log(fcv_r(2:end)),'+r');


%%%%% Social
load (['hcp_SOCIAL_LR_schaefer1000.mat']);
clear vorticity;

for sub=1:NSUB
    sub
    clear signal_filt Phases;
    ts=subject{sub}.schaeferts;
    for seed=1:N
        ts(seed,:)=detrend(ts(seed,:)-mean(ts(seed,:)));
        if sum(isnan(ts(seed,:)))==0
            signal_filt(seed,:)=filtfilt(bfilt,afilt,ts(seed,:));
            Xanalytic = hilbert(demean(signal_filt(seed,:)));
            Phases(seed,:) = angle(Xanalytic);
        end
    end
    ts=signal_filt(:,10:end-10);
    Phases=Phases(:,10:end-10);
    Tmax=size(Phases,2);
    fce(sub,:,:)=corrcoef(ts');
    for i=1:N
        sumphases=nansum(repmat(Cexp(i,:)',1,Tmax).*complex(cos(Phases),sin(Phases)))/nansum(Cexp(i,:));
        vorticity(i,:)=abs(sumphases);
    end
    fce2(sub,:,:)=corrcoef(vorticity');
end
FCbold_s=squeeze(mean(fce));
FCvortex_s=squeeze(mean(fce2));

    
numind=zeros(1,NR);
fcb_s=zeros(1,NR);
fcv_s=zeros(1,NR);
for i=1:N
    for j=1:N
        r=rr(i,j);
        index=floor(r/delta)+1;
        if index==NR+1
            index=NR;
        end
        mcc=FCbold_s(i,j);
        if ~isnan(mcc)
            fcb_s(index)=fcb_s(index)+mcc;
            numind(index)=numind(index)+1;
        end
        mcc=FCvortex_s(i,j);
        if ~isnan(mcc)
            fcv_s(index)=fcv_s(index)+mcc;
            numind(index)=numind(index)+1;
        end
    end
end

fcb_s=fcb_s./numind;
fcv_s=fcv_s./numind;

figure(2)
plot(log(xrange(2:end)),log(fcb_s(2:end)),'xk');
hold on;
plot(log(xrange(2:end)),log(fcv_s(2:end)),'*r');

save results_FCboldvortex_comparisson1000.mat xrange fcb_r fcv_r fcb_s fcv_s;
