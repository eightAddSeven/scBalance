evaluate <- function(TrueLabelsPath, PredLabelsPath, Indices = NULL){
  "
  Script to evaluate the performance of the classifier.
  It returns multiple evaluation measures: the confusion matrix, median F1-score, F1-score for each class, accuracy, percentage of unlabeled, population size. 
  
  The percentage of unlabeled cells is find by checking for cells that are labeled 'Unassigned', 'unassigned', 'Unknown', 'unknown', 'Nodexx', 'rand', or 'ambiguous'.
  
  Parameters
  ----------
  TrueLabelsPath: csv file with the true labels (format: one column, no index)
  PredLabelsPath: csv file with the predicted labels (format: one column, no index)
  Indices: which part of the csv file should be read (e.g. if more datasets are tested at the same time) (format: c(begin, end))
  
  Returns
  -------
  Conf: confusion matrix
  MedF1 : median F1-score
  F1 : F1-score per class
  Acc : accuracy
  PercUnl : percentage of unlabeled cells
  PopSize : number of cells per cell type
  "
  
  true_lab <- unlist(read.csv(TrueLabelsPath))
  pred_lab <- unlist(read.csv(PredLabelsPath))
  
  if (! is.null(Indices)){
    true_lab <- true_lab[Indices]
    pred_lab <- pred_lab[Indices]
  }
  
  unique_true <- unlist(unique(true_lab))
  unique_pred <- unlist(unique(pred_lab))
  
  unique_all <- unique(c(unique_true,unique_pred))
  # 计算混淆矩阵
  conf <- table(true_lab,pred_lab)
  pop_size <- rowSums(conf)
  # 使用正则替换，将预测标签中类似于 'Node1', 'Node2' 统一替换为 'Node'，方便后续当做“未标注”统一过滤
  pred_lab = gsub('Node..','Node',pred_lab)

  # 【核心步骤】生成去噪后的混淆矩阵 (Confusion Matrix)
  # table() 函数会自动交叉比对 true_lab 和 pred_lab 生成二维矩阵。
  # exclude 参数相当于一个黑名单，直接把那些被预测为“未知”、“未分配”的废弃样本从混淆矩阵的计算中剔除。
  conf_F1 <- table(true_lab,pred_lab,exclude = c('unassigned','Unassigned','Unknown','rand','Node','ambiguous','unknown'))

  # 初始化一个空的动态数组，用来存放【每一种细胞】算出来的 F1 分数（类似于 C++ 的 std::vector<double> F1;）
  F1 <- vector()

  # 初始化一个累加器，用来记录【所有预测正确的细胞总数】（即混淆矩阵对角线上的 TP 总和），为后面算总准确率做准备
  sum_acc <- 0

  # 开始大循环：遍历真实存在的每一种细胞类型（从 1 循环到类别总数）
  for (i in c(1:length(unique_true))){
  
    # 寻找对角线索引：判断混淆矩阵的列名（预测类）里，有没有和当前行名（真实类）匹配的列。
    # 返回的是一个布尔数组，比如 [FALSE, TRUE, FALSE...]
    findLabel = colnames(conf_F1) == row.names(conf_F1)[i]
  
    # 如果 sum(findLabel) > 0，说明模型至少预测出了一次这个类别（对应的列存在）
    if(sum(findLabel)){
    
      # 【计算精确率 Precision = TP / (TP + FP)】
      # conf_F1[i, findLabel] 是矩阵对角线的值（真正例 TP）
      # colSums(conf_F1)[findLabel] 是该列的总和（所有被预测为该类的样本数 TP + FP）
      prec <- conf_F1[i,findLabel] / colSums(conf_F1)[findLabel]
    
      # 【计算召回率 Recall = TP / (TP + FN)】
      # rowSums(conf_F1)[i] 是该行的总和（真实数据中该类的总样本数 TP + FN）
      rec <- conf_F1[i,findLabel] / rowSums(conf_F1)[i]
    
      # 防御性编程：防止下面算 F1 时出现分母为 0 的异常
      if (prec == 0 || rec == 0){
        F1[i] = 0
        } else{
        # 【计算 F1 分数】精确率和召回率的调和平均数公式
        F1[i] <- (2*prec*rec) / (prec + rec)
      }
    
      # 将当前类别的预测正确数量 (TP) 累加到总正确数中
      sum_acc <- sum_acc + conf_F1[i,findLabel]
    
    } else {
      # 如果对应的列根本不存在（说明模型一次都没猜对过这个类，完全漏报），当前类的 F1 直接判为 0
      F1[i] = 0
    }
  }

  # 过滤掉真实数据中数量等于 0 的幽灵类别（保证分母合法）
  pop_size <- pop_size[pop_size > 0]

  # 给 F1 数组里的每一个分数打上对应细胞类型的标签名（类似于给 C++ std::map 绑定 Key）
  names(F1) <- names(pop_size)

  # 计算所有类别 F1 分数的中位数，作为该模型的宏观评估指标之一
  med_F1 <- median(F1)

  # 获取送入评估的总样本数
  total <- length(pred_lab)

  # 暴力统计模型“交白卷”的次数：把预测标签中所有乱七八糟的“未知”标记加起来
  num_unlab <- sum(pred_lab == 'unassigned') + sum(pred_lab == 'Unassigned') + sum(pred_lab == 'rand') + sum(pred_lab == 'Unknown') + sum(pred_lab == 'unknown') + sum(pred_lab == 'Node') + sum(pred_lab == 'ambiguous')

  # 计算未标注率 = 废弃标签数 / 总样本数
  per_unlab <- num_unlab / total

  # 【计算全局准确率 Accuracy】 = 所有类别的正确预测总数(TP总和) / 参与评估的有效总样本数
  acc <- sum_acc/sum(conf_F1)

  # 将所有算好的指标打包进一个 list（R 语言的 list 类似于 Python 的字典或 C++ 的结构体 struct）
  result <- list(Conf = conf, MedF1 = med_F1, F1 = F1, Acc = acc, PercUnl = per_unlab, PopSize = pop_size)

  # 将打包好的评估结果返回给调用者
  return(result)
}

TruePath='E:/dataset/Single cell classification datasets/Intra-dataset/Zheng 68K/scVI_True_Labels.csv'
PredPath='E:/dataset/Single cell classification datasets/Intra-dataset/Zheng 68K/scVI_Pred_Labels.csv'
result=evaluate(TrueLabelsPath = TruePath,PredLabelsPath = PredPath)