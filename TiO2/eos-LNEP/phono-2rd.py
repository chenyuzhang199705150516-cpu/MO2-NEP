import os
import sys
from ase.io import read, write
from ase.optimize import FIRE

# 支持 LNEP 推理计算器 (基于 torchnep)
try:
    from torchnep.ase_calculator import LNEP
except ImportError:
    # 尝试加载备选源码路径
    fallback_path = "/home/zjq/Ga2O3-jisuanshuju/Claude-code/torchnep"
    if os.path.exists(fallback_path):
        sys.path.insert(0, fallback_path)
    try:
        from torchnep.ase_calculator import LNEP
    except ImportError:
        raise ImportError(
            "未找到 torchnep 模块，请先安装 torchnep 或将其加入 PYTHONPATH。\n"
            "安装方式示例: pip install torchnep"
        )


# 1. 确定模型文件路径 (优先命令行参数，其次匹配候选文件)
if len(sys.argv) > 1 and not sys.argv[1].startswith('-') and os.path.exists(sys.argv[1]):
    model_file = sys.argv[1]
else:
    model_candidates = ['nep5_best.txt', 'nep.txt', 'lnep_refined.txt', 'nep5.txt', 'model.pt']
    model_file = next((f for f in model_candidates if os.path.exists(f)), None)

if model_file is None or not os.path.exists(model_file):
    raise FileNotFoundError("未找到 NEP/LNEP 模型文件 (如 nep5_best.txt, nep.txt 等)")

# 2. 设备选择：默认 cpu，也可通过环境变量 LNEP_DEVICE=cuda 或 cpu 指定
device = os.environ.get('LNEP_DEVICE', 'cpu')
print(f"正在加载 LNEP 计算器: 模型={model_file}, 设备={device}")
calc = LNEP(model_file, device=device)

# 3. 读取结构文件 (优先 POSCAR-unit，若不存在则读取 POSCAR)
struct_file = 'POSCAR-unit' if os.path.exists('POSCAR-unit') else 'POSCAR'
if not os.path.exists(struct_file):
    raise FileNotFoundError("未找到结构文件 POSCAR-unit 或 POSCAR")

print(f"读取结构: {struct_file}")
ase_structure = read(struct_file)
ase_structure.calc = calc

# 4. 结构弛豫 (仅优化内部原子坐标，晶胞体积保持固定)
opt = FIRE(ase_structure, trajectory='relax.traj')
print(f"开始弛豫... 初始能量: {ase_structure.get_potential_energy():.4f} eV")
opt.run(fmax=0.01)

final_energy = ase_structure.get_potential_energy()
final_volume = ase_structure.get_volume()
num_atoms = len(ase_structure)
volume_per_atom = final_volume / num_atoms
energy_per_atom = final_energy / num_atoms

# 5. 打印详细结果
print("-" * 30)
print("弛豫完成。")
print(f"最终总能量 (Total Energy): {final_energy:.4f} eV")
print(f"平均能量 (Energy per atom): {energy_per_atom:.5f} eV/atom")
print(f"最终体积 (Final Volume):    {final_volume:.4f} A^3")
print("-" * 30)

with open('energy_vs_volume.txt', 'a') as f:
    # 写入格式：体积  总能量  单原子体积  单原子能量
    f.write(f"{final_volume:.6f}\t{final_energy:.6f}\t{volume_per_atom:.6f}\t{energy_per_atom:.6f}\n")

print("数据已写入到 energy_vs_volume.txt")

# 6. 保存弛豫后的结构
write('CONTCAR_ISIF2', ase_structure, format='vasp', sort=True)
print("结构已保存为 CONTCAR_ISIF2")
