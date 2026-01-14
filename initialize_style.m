function S=initialize_style(RuleNum,d,NOrder,K)
%RuleNum: number of fuzzy rules
%d: dimension of each input
%K: number of clusters
for k=1:K
    S{k,1}=eye(RuleNum*(1+d*NOrder));
end
end