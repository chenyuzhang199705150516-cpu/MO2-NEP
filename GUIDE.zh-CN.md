# MO₂-NEP

本仓库收录金红石型 GeO₂、SnO₂ 和 TiO₂ 的 LNEP 势函数、训练与验证数据，以及状态方程和弹性常数计算资料。三个体系分别训练，每个模型仅包含对应的金属元素和氧。使用时请按体系选择模型。

## 数据和模型

| 体系 | 训练集构型数 | 验证集构型数 | 每个构型的原子数 | 模型 | 性质计算 |
| --- | ---: | ---: | --- | --- | --- |
| [GeO₂](GeO2/train/) | 478 | 53 | 72、96、216 | [Ge–O](GeO2/train/nep5_best.txt) | [状态方程](GeO2/eos-LNEP/) · [弹性常数](GeO2/ec-LNEP/) |
| [SnO₂](SnO2/train/) | 144 | 16 | 72 | [Sn–O](SnO2/train/nep5_best.txt) | [状态方程](SnO2/eos-LNEP/) · [弹性常数](SnO2/ec-LNEP/) |
| [TiO₂](TiO2/train/) | 368 | 41 | 72 | [Ti–O](TiO2/train/nep5_best.txt) | [状态方程](TiO2/eos-LNEP/) · [弹性常数](TiO2/ec-LNEP/) |

每个体系的 `train/`、`eos-LNEP/` 和 `ec-LNEP/` 目录各存一份相同的 `nep5_best.txt`，便于在各目录直接调用。文件头为 `nep5_zbl`，包含 LNEP 扩展选项。仓库中的性质计算脚本使用 `torchnep.ase_calculator.LNEP` 加载模型。

### 训练文件

| `train/` 中的文件 | 内容 |
| --- | --- |
| `train.xyz`、`valid.xyz` | 已划分的扩展 XYZ 数据。每帧包含原子数、晶胞、总能量、维里张量、元素、坐标和力。 |
| `nep_generalization.in`、`run.py` | 模型与优化参数、训练入口。 |
| `output.log`、`loss.out` | 训练日志和损失记录。日志中的数据集 SHA-256 值可用于核对 XYZ 文件。 |
| `nep5_best.txt` | 根据验证集选出的模型。 |
| `*_train.out`、`*_test.out` | 训练集和验证集的能量、力、维里和应力预测及参考值。 |

GeO₂ 和 TiO₂ 还提供 `nep5_final.txt`、`training_summary.json`、`run_result.json` 和 `plot_nep_results.py`。SnO₂ 可复用 GeO₂ 的绘图脚本。

## 验证集误差

下表由各体系保存的 `energy_test.out`、`force_test.out` 和 `virial_test.out` 重新计算。文件后缀虽为 `_test`，其中的参考值与 `valid.xyz` 对应。**这些结果用于评价模型在选模验证集上的表现，仓库未提供独立测试集。**

| 体系 | 能量 RMSE（meV/原子） | 力 RMSE（eV/Å） | 维里 RMSE（meV/原子） |
| --- | ---: | ---: | ---: |
| GeO₂ | 1.494 | 0.07622 | 24.815 |
| SnO₂ | 0.730 | 0.03188 | 16.562 |
| TiO₂ | 1.021 | 0.07378 | 24.383 |

每行前半列是预测值，后半列是参考值。能量按每个构型的单原子能量统计，力按所有原子的三个笛卡尔分量统计，维里按每个构型归一到单原子的六个分量统计。

## 绘图和状态方程拟合

以下命令从仓库根目录运行。读取已有结果只需 Python、NumPy、SciPy 和 Matplotlib，无需加载势函数。将 `material` 改为 `GeO2`、`SnO2` 或 `TiO2` 即可切换体系。

```bash
python3 -m pip install numpy scipy matplotlib
material=GeO2
mkdir -p results
python3 GeO2/train/plot_nep_results.py --output-dir "$material/train" \
    --save "results/${material}_parity.png"
python3 "$material/eos-LNEP/fit_eos.py" "$material/eos-LNEP/e-v.dat" \
    --prefix "results/${material}_eos"
```

第一条 Python 脚本命令绘制能量、力和维里的预测值与参考值对比图。第二条读取 `e-v.dat` 的第 3、4 列，拟合三阶 Birch–Murnaghan 状态方程，输出拟合参数、曲线数据和图像。

每份 `e-v.dat` 有 11 个数据点，四列依次为晶胞体积（Å³）、晶胞总能量（eV）、单原子体积（Å³/原子）和单原子能量（eV/原子）。用随附脚本拟合得到以下结果。

| 体系 | 平衡体积 V₀（Å³/原子） | 体模量 B₀（GPa） |
| --- | ---: | ---: |
| GeO₂ | 9.3473 | 257.09 |
| SnO₂ | 12.1670 | 208.71 |
| TiO₂ | 10.4618 | 236.01 |

## 使用模型计算性质

需要额外安装 ASE、PyTorch 和支持上述 LNEP 模型的 TorchNEP。建议在对应目录的副本中运行，保留原始结果和日志。

- **固定体积弛豫**　在 `eos-LNEP/` 运行 `python3 phono-2rd.py`。脚本读取一个结构，固定晶胞并弛豫原子，将一个数据点追加到 `energy_vs_volume.txt`。生成完整曲线需要分别准备不同体积的结构。拟合新数据时使用 `python3 fit_eos.py energy_vs_volume.txt`。
- **弹性常数**　在 `ec-LNEP/` 运行 `python3 lnep_elastic.py --device cpu`，也可指定 `cuda`。脚本读取 `POSCAR` 和模型，弛豫晶胞与原子后用有限应变法计算弹性张量。输出的 `elastic_results.json` 包含离子弛豫和离子固定两组结果，单位为 GPa，分量顺序为 `xx, yy, zz, yz, xz, xy`。目录中已有的 `ELASTIC_TENSOR.in` 和 `ELASTIC_TENSOR` 保存了 6×6 矩阵，文件未注明对应哪种离子处理方式。

## 重新训练时的注意事项

- 以 `nep_generalization.in` 和 `output.log` 为准。`run.py` 开头的说明沿用了旧配置。三套配置均使用 SOAP 优化器，最多训练 5000 轮，从第 4000 轮进入第二阶段，早停耐心值为 300 轮。
- `run.py` 指定 CUDA，显式传入 `train.xyz`。该文件已经划分过，配置仍设置了 `valid_ratio 0.1`。复现原划分时，请先确认所用 TorchNEP 版本如何读取已有的 `valid.xyz`，避免再次拆分训练集。
- SnO₂ 的 `run.py` 会在脚本所在目录及其上级目录查找 `torchnep/__init__.py`。若只安装了 Python 包，需要调整这段路径查找逻辑。仓库保留了原始日志和脚本中的本机路径，未包含 TorchNEP 源码或训练用的 `.pt` 检查点。
