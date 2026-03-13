"""
数据分析实验主程序

本程序按照 target.md 的实验目标，完成以下实验内容：
1. 数据生成与加载
2. 数据探索与统计分析
3. 数据可视化
4. 结果输出

所有注释和输出使用简体中文。
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
import os

# 配置 matplotlib 支持中文显示
matplotlib.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans', 'Arial Unicode MS']
matplotlib.rcParams['axes.unicode_minus'] = False


def 生成实验数据(样本数量=100, 随机种子=42):
    """
    生成模拟实验数据集

    参数：
        样本数量 (int): 生成的数据样本数量，默认 100
        随机种子 (int): 随机数种子，确保结果可复现，默认 42

    返回：
        pd.DataFrame: 包含模拟数据的 DataFrame
    """
    np.random.seed(随机种子)

    # 生成时间序列（模拟30天数据）
    日期 = pd.date_range(start='2024-01-01', periods=样本数量, freq='D')

    # 生成模拟销售数据
    基础销售额 = 1000
    趋势 = np.linspace(0, 200, 样本数量)          # 上升趋势
    季节性 = 100 * np.sin(np.linspace(0, 4 * np.pi, 样本数量))  # 周期性波动
    噪声 = np.random.normal(0, 50, 样本数量)       # 随机噪声

    销售额 = 基础销售额 + 趋势 + 季节性 + 噪声

    # 生成模拟用户访问量
    访问量 = np.random.poisson(lam=500, size=样本数量) + 趋势.astype(int)

    # 生成模拟转化率
    转化率 = 销售额 / (访问量 * 10) * 100

    数据 = pd.DataFrame({
        '日期': 日期,
        '销售额': 销售额.round(2),
        '访问量': 访问量,
        '转化率': 转化率.round(4)
    })

    return 数据


def 统计分析(数据):
    """
    对数据集进行基本统计分析

    参数：
        数据 (pd.DataFrame): 待分析的数据集

    返回：
        dict: 包含各指标统计结果的字典
    """
    print("\n" + "=" * 50)
    print("          数据基本统计分析报告")
    print("=" * 50)

    print(f"\n【数据概览】")
    print(f"  总记录数：{len(数据)} 条")
    print(f"  时间范围：{数据['日期'].min().strftime('%Y-%m-%d')} 至 {数据['日期'].max().strftime('%Y-%m-%d')}")

    指标列表 = ['销售额', '访问量', '转化率']
    统计结果 = {}

    for 指标 in 指标列表:
        值 = 数据[指标]
        结果 = {
            '均值': 值.mean(),
            '中位数': 值.median(),
            '标准差': 值.std(),
            '最小值': 值.min(),
            '最大值': 值.max(),
        }
        统计结果[指标] = 结果

        print(f"\n【{指标}统计】")
        print(f"  均值：{结果['均值']:.2f}")
        print(f"  中位数：{结果['中位数']:.2f}")
        print(f"  标准差：{结果['标准差']:.2f}")
        print(f"  最小值：{结果['最小值']:.2f}")
        print(f"  最大值：{结果['最大值']:.2f}")

    return 统计结果


def 数据可视化(数据, 输出目录='.'):
    """
    生成数据可视化图表

    参数：
        数据 (pd.DataFrame): 待可视化的数据集
        输出目录 (str): 图表保存目录，默认当前目录
    """
    图表文件路径 = os.path.join(输出目录, 'experiment_results.png')

    图, 子图 = plt.subplots(2, 2, figsize=(14, 10))
    图.suptitle('数据分析实验结果', fontsize=16, fontweight='bold', y=0.98)

    # 子图1：销售额趋势折线图
    子图[0, 0].plot(数据['日期'], 数据['销售额'], color='steelblue', linewidth=1.5, label='日销售额')
    子图[0, 0].set_title('销售额趋势图')
    子图[0, 0].set_xlabel('日期')
    子图[0, 0].set_ylabel('销售额（元）')
    子图[0, 0].tick_params(axis='x', rotation=30)
    子图[0, 0].legend()
    子图[0, 0].grid(True, alpha=0.3)

    # 子图2：访问量柱状图（每10天聚合一次）
    数据['周期'] = (数据.index // 10) + 1
    周期销售 = 数据.groupby('周期')['访问量'].sum()
    子图[0, 1].bar(周期销售.index, 周期销售.values, color='coral', edgecolor='black', alpha=0.8)
    子图[0, 1].set_title('各周期访问量汇总')
    子图[0, 1].set_xlabel('周期（每10天）')
    子图[0, 1].set_ylabel('访问量（次）')
    子图[0, 1].grid(True, alpha=0.3, axis='y')

    # 子图3：销售额与访问量散点图
    子图[1, 0].scatter(数据['访问量'], 数据['销售额'], alpha=0.5, color='green', s=20)
    子图[1, 0].set_title('销售额与访问量相关性')
    子图[1, 0].set_xlabel('访问量（次）')
    子图[1, 0].set_ylabel('销售额（元）')
    子图[1, 0].grid(True, alpha=0.3)

    # 添加趋势线
    z = np.polyfit(数据['访问量'], 数据['销售额'], 1)
    p = np.poly1d(z)
    x_range = np.linspace(数据['访问量'].min(), 数据['访问量'].max(), 100)
    子图[1, 0].plot(x_range, p(x_range), 'r--', linewidth=2, label='趋势线')
    子图[1, 0].legend()

    # 子图4：转化率分布直方图
    子图[1, 1].hist(数据['转化率'], bins=20, color='mediumpurple', edgecolor='black', alpha=0.8)
    子图[1, 1].set_title('转化率分布直方图')
    子图[1, 1].set_xlabel('转化率（%）')
    子图[1, 1].set_ylabel('频次')
    子图[1, 1].grid(True, alpha=0.3, axis='y')

    plt.tight_layout()
    plt.savefig(图表文件路径, dpi=150, bbox_inches='tight')
    plt.close()

    print(f"\n【可视化结果】")
    print(f"  图表已保存至：{图表文件路径}")

    return 图表文件路径


def 生成报告(数据, 统计结果):
    """
    生成文本格式的实验分析报告

    参数：
        数据 (pd.DataFrame): 实验数据集
        统计结果 (dict): 统计分析结果

    返回：
        str: 报告文本内容
    """
    报告内容 = f"""
=====================================
        数据分析实验报告
=====================================

实验日期：{pd.Timestamp.now().strftime('%Y年%m月%d日')}
数据来源：模拟生成数据集

一、实验概述
------------
本次实验按照既定目标，对模拟生成的业务数据进行了全面分析，
包括销售额趋势、用户访问量及转化率等关键指标。

二、数据说明
------------
- 数据量：{len(数据)} 条记录
- 时间跨度：{数据['日期'].min().strftime('%Y年%m月%d日')} 至 {数据['日期'].max().strftime('%Y年%m月%d日')}
- 包含字段：日期、销售额、访问量、转化率

三、主要发现
------------
"""

    for 指标, 结果 in 统计结果.items():
        报告内容 += f"""
{指标}分析：
  - 平均水平：{结果['均值']:.2f}
  - 中位数：{结果['中位数']:.2f}
  - 波动程度（标准差）：{结果['标准差']:.2f}
  - 区间范围：[{结果['最小值']:.2f}, {结果['最大值']:.2f}]
"""

    报告内容 += """
四、实验结论
------------
1. 销售额呈现出整体上升趋势，同时存在明显的周期性波动；
2. 用户访问量与销售额存在正相关关系，访问量增加有助于提升销售额；
3. 转化率相对稳定，表明业务转化效率保持在合理水平；
4. 建议持续监控各项指标，针对低转化率时段进行专项优化。

五、实验总结
------------
本次实验成功完成了数据生成、统计分析和可视化全流程，
验证了 Python 数据分析工具链的有效性，达到了预期实验目标。

=====================================
"""
    return 报告内容


def main():
    """实验主函数"""
    print("=" * 50)
    print("      开始执行数据分析实验")
    print("=" * 50)

    # 第一步：生成实验数据
    print("\n[步骤 1/4] 正在生成实验数据...")
    数据 = 生成实验数据(样本数量=100, 随机种子=42)
    print(f"  数据生成完毕，共 {len(数据)} 条记录")
    print("\n  数据预览（前5行）：")
    print(数据.head().to_string(index=False))

    # 第二步：统计分析
    print("\n[步骤 2/4] 正在进行统计分析...")
    统计结果 = 统计分析(数据)

    # 第三步：数据可视化
    print("\n[步骤 3/4] 正在生成可视化图表...")
    # 确定输出目录（与脚本同级）
    输出目录 = os.path.dirname(os.path.abspath(__file__))
    数据可视化(数据, 输出目录=输出目录)

    # 第四步：生成报告
    print("\n[步骤 4/4] 正在生成实验报告...")
    报告 = 生成报告(数据, 统计结果)
    报告文件路径 = os.path.join(输出目录, 'experiment_report.txt')
    with open(报告文件路径, 'w', encoding='utf-8') as f:
        f.write(报告)
    print(f"  报告已保存至：{报告文件路径}")

    print(报告)

    print("\n" + "=" * 50)
    print("      实验执行完毕！")
    print("=" * 50)
    print("\n输出文件：")
    print(f"  - 可视化图表：experiment_results.png")
    print(f"  - 实验报告：experiment_report.txt")


if __name__ == '__main__':
    main()
