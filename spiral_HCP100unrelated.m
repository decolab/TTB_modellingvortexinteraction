clear all
close all

addpath(genpath('/home/usuario/Documentos/Work/The_turbulentbrain_old/TurbuToolboxMovie/spm12'));
addpath(genpath('/home/usuario/Documentos/Work/100UnrelatedHCP'));

downSRate = 2 ;                        % downsample the re-interpolation
xCord = -250:downSRate:250 ;    % coordinate re-interpolation, left hemisphere
yCord = -150:downSRate:200 ;
posValid= gifti('Glasser360.L.flat.32k_fs_LR.surf.gii');
load('parcels_2_schaefer.mat');

load('schaefer1000to100.mat')
actual=pwd;
Ncortical=64984;

cd('/home/usuario/Documentos/Work/DataSets/rfMRI_REST1_LR')
tmp=dir;

 nsub=1;
for sub=3:size(tmp,1)
    sub
    cd(tmp(sub).name)
    aa=ft_read_cifti('rfMRI_REST1_LR_Atlas_MSMAll.dtseries.nii');
    
    ts = aa.dtseries(1:Ncortical,:);
    clear aa
    cd ..
    
    
    
    N=size(ts,1);
    N=N/2;
    
    TR=0.72;  % Repetition Time (seconds)
    fnq=1/(2*TR);                 % Nyquist frequency
    flp = 0.008;                    % lowpass frequency of filter (Hz)
    fhi = 0.08;                    % highpass
    Wn=[flp/fnq fhi/fnq];         % butterworth bandpass non-dimensional frequency
    k=2;                          % 2nd order butterworth filter
    [bfilt,afilt]=butter(k,Wn);   % construct the filter
    
    %% Smoothing
    % filtro temp
    tss=ts;
    signal_filt=zeros(N,1200);
    for seed=1:N
        tss(seed,:)=detrend(tss(seed,:)-nanmean(tss(seed,:)));
        if isnan(ts(seed,1))
            signal_filt(seed,:)=tss(seed,:);
        else
            signal_filt(seed,:)=(filtfilt(bfilt,afilt,tss(seed,:)));
        end
    end
    signal_filt = signal_filt(:,20:end-20);
    
    % filtro espacial
    dist=zeros(1,N);
    ts=zeros(N,1161);
    for i=1:N
        membervec=[];
        for j=1:N
            dist(j)=sum((coordinates_left(i,:)-coordinates_left(j,:)).^2);
        end
        [aux index]=sort(dist,'ascend');
        membervec =index(1:60);
        gaussweight=exp(-aux(1:60)/16); %% 4 mm width
        ts(i,:)=gaussweight*signal_filt(membervec,:);
    end
    
    % compute phases for Kuramoto
    Phases=zeros(N,1161);
    for seed=1:N
        ts(seed,:)=detrend(ts(seed,:)-nanmean(ts(seed,:)));
        Xanalytic = hilbert(ts(seed,:)-mean(ts(seed,:)));
        Phases(seed,:) = angle(Xanalytic);
    end
    
    
    % to compute the curl in a regular grid
    
    dataIn=ts;
    
    x = double(posValid.vertices(:,1));
    y = double(posValid.vertices(:,2));
    % k = convhull(x,y);
    k = alphaShape(x,y,4) ;
    [a, b] = k.boundaryFacets();
    
    bw = poly2mask(b(:,1)-min(xCord)+1,b(:,2)-min(yCord)+1,max(yCord)-min(yCord)+1,...
        max(xCord)-min(xCord)+1);
    
    
    mask = double(bw(1:downSRate:end,1:downSRate:end)) ;
    mask(mask==0) = nan ;
    
    [X,Y] = meshgrid(xCord, yCord);
    sigSSpec = dataIn ;
    
    % interpolation
    
    warning('off')
    for iTime=1:size(dataIn,2)
        sigSSpec_reshape(:,:,iTime) = griddata(double(posValid.vertices(:,1)),...
            double(posValid.vertices(:,2)),sigSSpec(:,iTime),X,Y,'cubic') ;
        sigSSpec_reshape(:,:,iTime) = sigSSpec_reshape(:,:,iTime).*mask ;
    end
    
    
    % compute the curl
    
    expansion_threshold = 1;
    phase_df_threshold = pi/6;
    
    temp1_smooth_phase_sur = nan(size(sigSSpec_reshape));
    for irow = 1:size(temp1_smooth_phase_sur,1)
        for icol = 1:size(temp1_smooth_phase_sur,2)
            temp1 = sigSSpec_reshape(irow,icol,:);
            if nansum(temp1(:))~=0
                temp1_smooth_phase_sur(irow,icol,:) = angle(hilbert(temp1(:)));
            end
            
        end
    end
    
    
    
    phaseSig = temp1_smooth_phase_sur;
    spiral_filt_nega_sur = [];
    spiral_filt_pos_sur = [];
    Vx_flowmap_norm_phase = [];
    Vy_flowmap_norm_phase = [];
    spiral_size_nega_sur= [];
    spiral_size_pos_sur = [];
    vPhaseX = zeros(size(phaseSig)) ;
    vPhaseY = zeros(size(phaseSig)) ;
    KuraVertexGrid = nan(size(phaseSig));
    
    for iTime = 1:size(phaseSig,3)
        for iX = 1:size(phaseSig,1)
            vPhaseX(iX,2:end-1,iTime) = (anglesubtract(phaseSig(iX,3:end,iTime),phaseSig(iX,1:end-2,iTime)))/2 ;
        end
        for iY = 1:size(phaseSig,2)
            vPhaseY(2:end-1,iY,iTime) = (anglesubtract(phaseSig(3:end,iY,iTime),phaseSig(1:end-2,iY,iTime)))/2 ;
        end
        for iX = 2:size(phaseSig,1)-1
            for iY = 2:size(phaseSig,2)-1
                KuraVertexGrid(iX,iY,iTime)= abs(nansum(nansum(exp(1i*phaseSig(iX-1:iX+1,iY-1:iY+1,iTime)))))/9;
            end
        end
    end
    Vx_flowmap_norm_phase = -vPhaseX./sqrt(vPhaseX.^2+vPhaseY.^2) ; % standardize vector length as 1
    Vy_flowmap_norm_phase = -vPhaseY./sqrt(vPhaseX.^2+vPhaseY.^2) ; % standardize vector length as 1
    
    clearvars vPhaseX  vPhaseY phaseSig
    
    % the curl
    curlz = [];
    cav = [];
    for time = 1:size(Vx_flowmap_norm_phase,3)
        temp1_vx = Vx_flowmap_norm_phase(:,:,time);
        temp1_vy = Vy_flowmap_norm_phase(:,:,time);
        [x,y] = meshgrid(1:size(temp1_vx,2),1:size(temp1_vx,1));
        [curlz(:,:,time) cav(:,:,time)]  = curl(x,y,temp1_vx,temp1_vy);  % curl value of phase vector field
        x_arrow(:,:,time)=x;
        y_arrow(:,:,time)=y;
    end
    cav_filt_pos = curlz;
    cav_filt_pos(cav_filt_pos<1) = 0;      % detect only anticlockwise vorties
    cav_filt_pos(isnan(cav_filt_pos)) = 0; % filter out data points with curl value < 1
    
    
    cav_filt_nega = curlz; % detect only clockwise vorties
    cav_filt_nega(cav_filt_nega>-1) = 0;
    cav_filt_nega(isnan(cav_filt_nega)) = 0; % filter out voxels points with curl value > -1
    %% Compare Kura and Curl
    
    load('grid2parcels.mat');
    
    % 1000 from vertex Kuramoto normal
    
    for seed=1:500
        membervec=[];
        for i=1:N
            if vertex2mil(i)==seed
                membervec =[membervec i];
            end
        end
        Kura1000(seed,:)=abs(nansum(exp(1i*Phases(membervec,:)),1))/length(membervec);
        
    end
    
    % Kuramoto & Curl from Grid2Parcels
    for seed=1:500
        suma=zeros(1,1161);
        suma3=zeros(1,1161);
        for ii=1:size(X,1)
            for jj=1:size(Y,2)
                if grid2parcels(ii,jj)==seed && ~isnan(squeeze(curlz(ii,jj,1)))
                    suma=suma+abs(squeeze(curlz(ii,jj,:)))';
                end
                if grid2parcels(ii,jj)==seed && ~isnan(squeeze(KuraVertexGrid(ii,jj,1)))
                    suma3=suma3+abs(squeeze(KuraVertexGrid(ii,jj,:)))';
                end
            end
        end
        spiral1000(seed,:)=suma;
        KuraGrid1000(seed,:)=suma3;
    end
    
    KuraGrid1000 = KuraGrid1000/max(KuraGrid1000(:));
    spiral1000 = spiral1000/max(spiral1000(:));
    
    
    
    % correlating things
    GBCKuraGrid = nanmean(KuraGrid1000,2);
    GBCspirals = nanmean(abs(spiral1000),2);
    
    corrKuraSpiral_spatial(nsub)=corr2(GBCKuraGrid,GBCspirals);
    noneq_grid(nsub,:,:)=sum(curlz,3);
    
    corrKuraSpiral_spatialtemporal(nsub)=corr2(KuraGrid1000(:),abs(spiral1000(:)));
    
    turbu_from_spiral(nsub) = std(abs(spiral1000(:)));
    turbu_from_kura(nsub) = std(KuraGrid1000(:));
 
    for seed=1:500
        correlas1(seed)=corr2(KuraGrid1000(seed,:),abs(spiral1000(seed,:)));
    end
    corrKuraSpiral_temporal(nsub)=  nanmean(correlas1);

    
    
    
    %% 100 from vertex
    
    
    for seed=1:50
        membervec=[];
        for i=1:N
            if vertex2cien(i)==seed
                membervec =[membervec i];
            end
        end
        Kura100_from_vertex(seed,:)=abs(nansum(exp(1i*Phases(membervec,:)),1))/length(membervec);
    end
    
    %% Schaefer 100 from 1000
    for seed=1:500
        membervec=[];
        for i=1:N
            if vertex2mil(i)==seed
                membervec =[membervec i];
            end
        end
        ts1000(seed,:)=nanmean(signal_filt(membervec,:));
    end
    
    Phases1000=zeros(N,1161);
    for seed=1:500
        Xanalytic = hilbert(ts1000(seed,:)-mean(ts1000(seed,:)));
        Phases1000(seed,:) = angle(Xanalytic);
    end
    
    for seed=1:50
        membervec=[];
        for i=1:500
            if schaefer1000to100(i)==seed
                membervec =[membervec i];
            end
        end
        Kura100_from_sch1000(seed,:)=abs(nansum(exp(1i*Phases1000(membervec,:)),1))/length(membervec);
    end
    
    %%
    
    for t=1:1161
        corr100vortex_from1000andvertex_time(nsub,t)=corr2(Kura100_from_sch1000(:,t),Kura100_from_vertex(:,t));
    end
    
  
    corr100vortex_from1000andvertex_spatime(nsub)=corr2(Kura100_from_sch1000(:),Kura100_from_vertex(:))
    
    
        nsub=nsub+1
    
end

cd(actual)


save comparing_spirals_vortex.mat corr100vortex_from1000andvertex_time corr100vortex_from1000andvertex_spatime ...
    corrKuraSpiral_temporal corrKuraSpiral_spatial corrKuraSpiral_spatialtemporal turbu_from_spiral turbu_from_kura noneq_grid




% figure(1) 
% subplot(1,2,1); imagesc(KuraGrid1000);
% subplot(1,2,2); imagesc(abs(spiral1000));
%
% corr2(KuraGrid1000(:),abs(spiral1000(:)))
% corr2(Kura1000(:),abs(spiral1000(:)))
% corr2(KuraGrid1000(:),Kura1000(:))
%
%
%
% % test correct time corr
% for seed=1:500
%     tmp = squeeze(KuraGrid1000(seed,:));
%     minT=min(tmp);
%     maxT=max(tmp);
%     test(seed,:)= -tmp+(maxT+minT);
%     delta=mean(tmp)-mean(test(seed,:));
%     %test(seed,:)=test(seed,:)+delta;
% end
% figure(1)
% subplot(1,3,1);imagesc(Kura1000)
% subplot(1,3,2);imagesc(KuraGrid1000)
% subplot(1,3,3);imagesc(abs(spiral1000))
% 
% 
% 
% figure(2)
% subplot(1,3,1);     pcolor(x,y,curlz(:,:,100));
% axis([100 140, 120 130])
% subplot(1,3,2);     pcolor(x,y,KuraVertexGrid(:,:,100));
% axis([100 140, 120 130])
% subplot(1,3,3);     pcolor(x,y,phaseSig(:,:,100));
% axis([100 140, 120 130])
% 
% 
% figure()
% for ii=1:400
%     subplot(1,2,1)
%     pcolor(x,y,KuraVertexGrid(:,:,ii));
%     shading interp
%     subplot(1,2,2)
%     pcolor(x,y,abs(curlz(:,:,ii)));
%     
%     
%     % quiver(x_arrow(:,:,ii),y_arrow(:,:,ii),Vx_flowmap_norm_phase(:,:,ii),Vy_flowmap_norm_phase(:,:,ii),'y');
%     hold off
%     colormap('copper');
%     
%     %axis([100 110, 120 130])
%     drawnow
%     pause(0.4)
% end
%
% figure()
% for ii=1:400
%     subplot(1,2,1)
%     imagesc(Vx_flowmap_norm_phase(:,:,ii))
%     subplot(1,2,2)
%     imagesc(Vy_flowmap_norm_phase(:,:,ii))
%     drawnow
%     pause(0.1)
% end


%