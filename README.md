# Marshall Quotient 中文 GUI

这是纤维增强沥青混凝土 (FRAC) 多目标预测系统的独立 Streamlit 中文部署版本。

## 在线访问

[https://marshall-quotient-gui-cn.streamlit.app/](https://marshall-quotient-gui-cn.streamlit.app/)

## 功能

- 输入 15 个配合比和材料参数。
- 预测马歇尔模量 (MQ)、马歇尔稳定度 (MS) 和马歇尔流值 (FV)。
- 展示 SHAP 力图、SHAP 瀑布图。
- 计算并展示 LCA 成本、碳足迹、能耗及 MQ 归一化指标。

## 本地运行

```powershell
pip install -r requirements.txt
streamlit run app.py
```

## Streamlit Cloud 部署

在 Streamlit Community Cloud 中选择本仓库、目标分支和入口文件：

```text
app.py
```

本仓库包含 `packages.txt`，用于在 Linux 云端安装 `fonts-noto-cjk`，避免中文 Matplotlib 图表显示为方框。
部署环境固定使用 Python 3.12，Python 依赖版本记录在 `requirements.txt` 中。

部署版会缓存模型和解释器、检测未拉取的 Git LFS 指针、提示训练域外输入，并在 SHAP 解释失败时保留预测和 LCA 功能。SHAP 图基于代理树模型，只用于局部关联解释，不代表完整 Voting 集成的严格贡献或因果关系。

## 模型文件

GUI 启动时会从仓库根目录下的 `models/` 加载以下文件：

```text
models/MQ_voting_model.joblib
models/MS_voting_model.joblib
models/FV_voting_model.joblib
models/MQ_explainer.dill
models/MS_explainer.dill
models/FV_explainer.dill
models/scaler.joblib
```

这些二进制模型文件建议用 Git LFS 管理。
