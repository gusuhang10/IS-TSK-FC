function [x,xt,y,yt,v,b]=preproc(data,N,M)
% v——聚类中心
%b——方差
% [Na,da]=size(data);
m_d=std(data);
% di=find(m_d~=0);
% data=data(:,di);
data=data(:,m_d~=0);
[Na,da]=size(data);

x=data(1:N,1:da-1);
y=data(1:N,da);
xt=data(N+1:Na,1:da-1);
yt=data(N+1:Na,da);

if N>1000
    data0=x(1:round(N./1000):N,:);
else
    data0=x;
end

[v,U,~] = fcm(data0,M,2);
[N0,d0]=size(data0);
for i=1:M
    v1=repmat (v(i,:),N0,1);
    u=U(i,:);
    uu=repmat (u',1,d0);
    b(i,:)=sum((data0-v1).^2.*uu,1)./sum(uu)./1;
end

end
