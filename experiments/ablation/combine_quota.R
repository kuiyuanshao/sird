source("extract_quota.R")
suppressPackageStartupMessages(library(dplyr))
ids <- sprintf("%04d",1:20)
read_long <- function(f){load(f); result_long}
files <- list.files(root,"^0[0-9]{3}\\.RData$",recursive=TRUE,full.names=TRUE)
lap <- bind_rows(lapply(files,read_long))
wide <- function(group){
 surv <- startsWith(group,"Sample")
 study <- if(surv)"survival" else "nutrition"
 st <- if(surv)group else "NUTRITION"
 model <- if(surv)"COX" else group
 prefix <- sprintf("../%s/simulations/results/results_%s_",study,group)
 if(surv){
   load(paste0(prefix,"VAL.RData"))
   stopifnot(nrow(coeff)==500)
   vars <- envs$survival$vars_vec
   truth <- sapply(coeff[vars],function(v)mean(log(as.numeric(v))))
 } else {
   tab <- envs$nutrition[[paste0("dgp_",tolower(group))]]
   vars <- tab$Covariate
   truth <- setNames(tab$Truth,vars)
 }
 load(paste0(prefix,"SIRD.RData"))
 idx <- function(x)match(paste("SRS",ids),paste(x$Design,x$ID))
 co <- coeff[idx(coeff),]; se <- se[idx(se),]; ci <- ci[idx(ci),]
 stopifnot(all(co$ID==ids),all(se$ID==ids),all(ci$ID==ids))
 trans <- if(surv)function(v) log(as.numeric(v)) else as.numeric
 bind_rows(lapply(vars,function(v)data.frame(Setting=st,Model=model,Design="SRS",Method="Bootstrap",ID=ids,
   Covariate=v,Coeff=trans(co[[v]]),SE=as.numeric(se[[v]]),Lower=trans(ci[[paste0(v,".lower")]]),
   Upper=trans(ci[[paste0(v,".upper")]]),Truth=truth[[v]])))
}
v <- "../vccc/simulations/results/results_"
vb <- read_long(paste0(v,"SIRD.RData")) |> filter(Design=="SRS",ID %in% ids) |>
 mutate(Method="Bootstrap",Setting="VCCC") |>
 left_join(read_long(paste0(v,"VAL.RData")) |> select(Model,Covariate,Truth=Coeff),by=c("Model","Covariate"))
boot <- bind_rows(lapply(c("SBP","HTN","SampleE","SampleOE"),wide),vb)
stopifnot(nrow(boot)==1320)
targets <- distinct(boot,Setting,Model,Covariate,Truth)
combined_long <- bind_rows(boot,left_join(lap,targets,by=c("Setting","Model","Covariate")))
summary_table <- combined_long |> group_by(Setting,Model,Covariate,Method) |>
 summarise(n=n_distinct(ID),Truth=first(Truth),Mean=mean(Coeff),
 MeanAbsBias=100*abs(Mean-Truth)/abs(Truth),MeanAbsPctError=100*mean(abs(Coeff-Truth))/abs(Truth),
 Mean_SE=mean(SE),Empirical_SE=sd(Coeff),SE_ratio=Mean_SE/Empirical_SE,.groups="drop")
print(filter(summary_table,!is.finite(SE_ratio)))
print(table(summary_table$n))
stopifnot(length(files)==720,nrow(combined_long)==13200,nrow(summary_table)==660,
 all(summary_table$n==20),all(is.finite(summary_table$SE_ratio)),all(is.finite(summary_table$MeanAbsBias)))
save(combined_long,summary_table,file=file.path(root,"results_COMBINED.RData"))
write.csv(combined_long,file.path(root,"results_coefficients.csv"),row.names=FALSE)
write.csv(summary_table,file.path(root,"results_summary.csv"),row.names=FALSE)
