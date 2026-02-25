
# 导入PyTorch深度学习框架核心模块
import torch

# 从scikit-learn库导入评估指标计算函数
from sklearn.metrics import roc_auc_score, accuracy_score


# ==================== 4. 训练与评估函数 ====================
# 支持混合精度训练的训练函数
def train_epoch_amp(model, loader, optimizer, criterion, device, scaler, use_amp=True):
    model.train()  # 将模型设置为训练模式
    total_loss = 0  # 初始化累计损失值
    
    for data in loader:  # 遍历数据加载器中的每个批次
        data = data.to(device)  # 将数据移动到指定的计算设备
        optimizer.zero_grad()  # 清零优化器的梯度缓存
        
        if use_amp and device.type == 'cuda':
            # 使用混合精度训练
            with torch.amp.autocast('cuda'):
                out = model(data)  # 前向传播
                loss = criterion(out, data.y)  # 计算损失
            
            # 反向传播（缩放梯度）
            scaler.scale(loss).backward()
            # 更新参数（缩放优化器步骤）
            scaler.step(optimizer)
            # 更新缩放器
            scaler.update()
        else:
            # 常规训练
            out = model(data)  # 前向传播
            loss = criterion(out, data.y)  # 计算损失
            loss.backward()  # 反向传播
            optimizer.step()  # 更新参数
        
        total_loss += loss.item() * data.num_graphs  # 累计加权损失
    
    return total_loss / len(loader.dataset)  # 返回平均损失值

@torch.no_grad()  # 装饰器：禁用梯度计算，节省内存并加速推理过程
def evaluate(model, loader, device):  # 定义模型评估函数
    model.eval()  # 将模型设置为评估模式，禁用dropout等训练时的行为
    preds, labels = [], []  # 初始化预测结果和真实标签列表
    for data in loader:  # 遍历验证集数据加载器
        data = data.to(device)  # 将数据移动到指定设备
        out = model(data)  # 获取模型预测输出（logits）
        preds.append(torch.sigmoid(out).cpu())  # 应用sigmoid函数转换为概率值，并移回CPU
        labels.append(data.y.cpu())  # 提取真实标签并移回CPU
    preds = torch.cat(preds).numpy()  # 合并所有预测结果并转换为NumPy数组
    labels = torch.cat(labels).numpy()  # 合并所有真实标签并转换为NumPy数组
    auc = roc_auc_score(labels, preds)  # 计算ROC-AUC评分
    acc = accuracy_score(labels, (preds > 0.5).astype(int))  # 计算准确率（阈值设为0.5）
    return auc, acc  # 返回AUC和准确率两个评估指标