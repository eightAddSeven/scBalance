import torch
import torch.utils.data as Data

def Weighted_Sampling(train_label = None):

    '''

    :param train_label: Input train label (in tensor) to calculate sampling weight
    :return: Pytorch Weighted Sampler
    '''
    # 计算每个类别的样本数量(类比于cpp中的map<int, int> class_sample_count)
    class_sample_count = torch.tensor(
        [(train_label == t).sum() for t in torch.unique(train_label, sorted=True)])

    # 计算每个类别的权重，权重与样本数量成反比(张量形式)
    weight = 1. / class_sample_count.float()
    # 为每个样本分配权重
    samples_weight = torch.tensor([weight[t] for t in train_label])
    # 创建WeightedRandomSampler对象(有放回的随机采样)
    sampler = Data.WeightedRandomSampler(samples_weight, len(samples_weight))

    return sampler

