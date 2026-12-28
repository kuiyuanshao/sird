suppressPackageStartupMessages({library(survival); library(mitools); library(arrow)})
arrow::set_cpu_count(1)
root <- "simulations/LAPLACE_QUOTA"
read_defs <- function(path,keys,env) {
 for(x in parse(path)) if(is.call(x) && identical(x[[1]],as.name("<-")) && as.character(x[[2]])[1] %in% keys) eval(x,env)
}
study_env <- function(d) {
 e <- new.env()
 read_defs("../../R/core_functions.R","match_types",e)
 read_defs(paste0("../",d,"/00_utils_functions.R"),"match_types",e)
 read_defs(paste0("../",d,"/04_retrieve_estimates.R"),c("f_surv","f_htn","f_sbp","jump_distance","f_lm","f_bin","f_cox","pool_three","make_rows","report_effect"),e)
 read_defs(paste0("../",d,"/05_generate_results.R"),c("vars_vec","dgp_sbp","dgp_htn"),e)
 e
}
envs <- lapply(setNames(c("nutrition","survival","vccc"),c("nutrition","survival","vccc")),study_env)
extract <- function(path) {
 out <- sub("parquet$","RData",path)
 if(file.exists(out))return(NULL)
 id <- sub(".parquet$","",basename(path))
 method <- basename(dirname(path))
 setting <- basename(dirname(dirname(path)))
 d <- switch(setting,NUTRITION="nutrition",VCCC="vccc","survival")
 e <- envs[[d]]
 if(d=="vccc") {
   data <- read.csv("../vccc/data/data.csv")
   forms <- list(e$f_lm("_v"),e$f_bin("_v"),e$f_cox("_v"))
 } else {
   load(sprintf("../%s/data/True/%s.RData",d,id))
   forms <- if(d=="nutrition") list(SBP=e$f_sbp,HTN=e$f_htn) else list(COX=e$f_surv)
 }
 cols <- unique(c("imp_id",unlist(lapply(forms,all.vars))))
 dat <- e$match_types(as.data.frame(read_parquet(path,col_select=all_of(cols))),data)
 imps <- split(dat,dat$imp_id)
 stopifnot(length(imps)==20L)
 if(d=="vccc") result_long <- e$pool_three(imps,"SRS",method,id) else {
   result_long <- do.call(rbind,lapply(names(forms),function(mt){
     f <- forms[[mt]]
     fits <- lapply(imps,function(x){
       if(mt=="SBP")return(lm(f,x))
       if(mt=="COX")return(coxph(f,data=x))
       if(sum(unique(x$hypertension))==3)x$hypertension <- x$hypertension-1
       glm(f,data=x,family=binomial)
     })
     capture.output(s <- summary(MIcombine(fits)),file=nullfile())
     stopifnot(nrow(s)==length(e$vars_vec))
     data.frame(Model=mt,Design="SRS",Method=method,ID=id,Covariate=e$vars_vec,Coeff=s$results,SE=s$se,Lower=s[["(lower"]],Upper=s[["upper)"]])
   }))
 }
 result_long$Setting <- setting
 save(result_long,file=paste0(out,".tmp"))
 stopifnot(file.rename(paste0(out,".tmp"),out))
 NULL
}
if(sys.nframe()==0){
 paths <- list.files(root,"parquet$",recursive=TRUE,full.names=TRUE)
 stopifnot(length(paths)==720)
 cl <- parallel::makeCluster(8,outfile=file.path(root,"extract.log"))
 parallel::clusterEvalQ(cl,source("extract_quota.R"))
 invisible(parallel::parLapplyLB(cl,paths,extract,chunk.size=1))
 parallel::stopCluster(cl)
}
