# Citi Bike 共享单车潮汐流动时空可视化系统

本项目为《计算机可视化》期末论文的配套源码。基于纽约 Citi Bike 2025 年 9 月的真实运营数据，构建了多视图联动的交互式可视化系统，并结合大语言模型实现了自然语言辅助查询。

## 技术栈
- 数据处理：Python, Pandas, PyArrow
- 可视化与 Web 框架：Streamlit, Plotly, PyDeck
- AI 模块：规则型 Mock 解析器（预留 LLM API 接口）

## 文件结构
- `download.py`：数据下载脚本（带断点续传）
- `analyze.py`：数据清洗、质量画像与起始站点-小时聚合
- `od_flow.py` / `od_insights.py`：O-D 流向聚合与潮汐指标计算
- `app.py`：Streamlit 交互式可视化主程序

## 运行
1. 安装依赖：
   `pip install -r requirements.txt`
2. 下载数据并预处理（需先运行下载）：
   `python download.py` -> `python analyze.py` -> `python od_flow.py`
3. 启动可视化系统：
   `streamlit run app.py`

## 📊 核心发现
系统揭示了城市通勤的“潮汐反转”现象：早高峰曼哈顿中城呈现大面积蓝色（净流入），外围住宅区呈红色（净流出）；晚高峰则发生完美的反向反转，量化了职住分离对交通系统的冲击。