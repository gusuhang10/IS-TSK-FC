function preY=IS_TSK_FC(X,iniY,RuleNum,HI,NOrder,H,lumbda,T)
%X: the inputs
%iniY: the initial labels
%K: number of clusters
%RuleNum: number of fuzzy rules
%NOrder: order of TSK
%lumbda: regularization parameter
[N,d]=size(X);    
%the center of the kth cluster obtained by FCM: reffer to Deep Takagi–Sugeno–Kang Fuzzy Classifier With Shared Linguistic Fuzzy Rules
%[RuleBunch,~]=GetRuleBunch(RuleNum,HI,d,[]);
%Delta=ones(RuleNum,d);
%Xg=fromXtoZ_N_Order_1_c(X,RuleBunch,Delta,NOrder);
[~,~,~,~,v,b]=preproc([X';iniY']',N,RuleNum);
Xg=fromXtoZ_N_Order_1_c(X,v,b,NOrder);
aa=isnan(Xg);
for iii=1:size(aa,2)
    ponan=find(aa(:,iii)==1);
    Xg(ponan,iii)=0.00001;
end
preYt=iniY;
termination=0;
tol=0.001;
eX=ones(N,1);
t=0;
som=1;
PgkMat=zeros(RuleNum*(d*NOrder+1),length(unique(preYt)));
PgktMat=zeros(RuleNum*(d*NOrder+1),length(unique(preYt)));
qkMat=zeros(length(unique(preYt)),1);
S=initialize_style(RuleNum,d,NOrder,length(unique(preYt)));%initialize each style matrix in S corresponds each cluster
while som>tol && termination==0 && t<=T
    labels=unique(preYt);
    dis=zeros(N,length(labels));    
    for k=1:length(labels)
        pok=find(preYt==labels(k));
        ek=ones(length(pok),1);
        Xgk=Xg(pok,:);
        tk1=Xgk*S{k,1};
        tk2=ek'*tk1;
        Hk=tk1'*tk1-tk2'*tk2;
        [V,D]=eig(Hk);
        [~,minPos]=min(diag(D));
        Pgk=V(:,minPos);
        qk=-tk2*Pgk/(ek'*ek);
        PgkMat(:,k)=Pgk;
        qkMat(k,1)=qk;
        eyeI=eye(RuleNum*(1+d*NOrder));
        %Sk is determined by following X. Fang et al.,“Flexible affinity matrix learning for unsupervised and
        %semisupervised classification,”IEEE Trans. Neural Netw. Learn. Syst.,vol.30, no.4, pp.1133–1149,Apr.2019    
        Skh=S{k,1};
        for h=1:H
            ak=Xgk*Skh*Pgk+qk*ek;
            Sk=eyeI-0.5/lumbda*(Xgk'*ak*Pgk');
            fprintf('h=%d  norm(Sk-Skh)=%d\n',h,norm(Sk-Skh));
            if norm(Sk-Skh)<0.001                
                S{k,1}=Sk;
                dis(:,k)=Xg*(S{k,1})'*Pgk+qk*eX;
                fprintf('lumbda=%d\n',lumbda);
                break;
            end
            Skh=Sk;
        end        
    end  
    K=length(unique(preYt));
    fprintf('som=%d\n',norm(PgktMat-PgkMat)/K);
    som=norm(PgktMat-PgkMat)/K;     
    [~,preY]=min(abs(dis),[],2);%predicted labels based on the distance measure
    fprintf('t=%d  nmi=%d\n',t,nmi(preYt,preY));
    if nmi(preYt,preY)>0.9999
        termination=1;
    end
    preYt=preY;    
    PgktMat=PgkMat;
    t=t+1;
    clear dis
end
clear preYt PgktMat PgkMat S qkMat K Xg
end  

function [RuleBunch,RuleList]=GetRuleBunch(RuleNum,HI,D,RuleList)
    for i=1:RuleNum
        [~,RuleList]=ChooseRules(HI,D,RuleList);
    end
    RuleBunch=RuleList(end-RuleNum+1:end,:)/HI;
end

function [OneRule,RuleList]=ChooseRules(HI,D,RuleList)
%每一维从0~1间的HI+1级规则中选一个，选择结果在RuleList中不包含。所选的级别（整数）向量存于RuleList中，返回的OneRule为规则中心
    OneRuleX=zeros(1,D);
    while true
        for i=1:D
            OneRuleX(i)=randperm(HI+1,1)-1;
        end
        Repeated=HasBeenChoosed(OneRuleX,RuleList);
        if Repeated==false
            RuleList=[RuleList;OneRuleX];
            break;
        end
    end
    
    OneRule=OneRuleX/HI;
    clear OneRuleX
end

function [exist]=HasBeenChoosed(OneRule,RuleList)
%判断集合是否在集合列表M中，v为行向量，M每行是一个数组
    exist=false;
    
    if isempty(RuleList)
        return;
    end
    
    [rr,rc]=size(RuleList);
    for i=1:rr
        if length(OneRule(OneRule==RuleList(i,:)))==rc
            exist=true;
            break;
        end
    end
end