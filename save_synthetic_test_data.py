# save_synthetic_test_data.py
import os
from pathlib import Path

nodes_csv = r"""Wallet_ID,label
seed_0,illicit
seed_0_m0,unknown
seed_0_m1,unknown
seed_0_m2,unknown
seed_0_m3,unknown
seed_0_m4,unknown
seed_0_m5,unknown
seed_0_i0,unknown
seed_0_i1,unknown
seed_0_c0,licit
seed_0_c1,licit
seed_0_c2,unknown
seed_1,illicit
seed_1_m0,unknown
seed_1_m1,unknown
seed_1_m2,unknown
seed_1_m3,unknown
seed_1_m4,unknown
seed_1_m5,unknown
seed_1_i0,unknown
seed_1_i1,unknown
seed_1_c0,licit
seed_1_c1,licit
seed_1_c2,unknown
seed_2,illicit
seed_2_m0,unknown
seed_2_m1,unknown
seed_2_m2,unknown
seed_2_m3,unknown
seed_2_m4,unknown
seed_2_m5,unknown
seed_2_i0,unknown
seed_2_i1,unknown
seed_2_c0,licit
seed_2_c1,licit
seed_2_c2,unknown
noise_0,licit
noise_1,licit
noise_2,licit
noise_3,licit
noise_4,licit
noise_5,licit
noise_6,licit
noise_7,licit
noise_8,licit
noise_9,licit
"""

edges_csv = r"""Source_Wallet_ID,Dest_Wallet_ID,Timestamp,Amount,Token_Type
seed_0,seed_0_m0,1718000000,1700.123456,BTC
seed_0,seed_0_m1,1718000040,1600.234567,BTC
seed_0,seed_0_m2,1718000080,1550.345678,USDT
seed_0,seed_0_m3,1718000120,1400.456789,ETH
seed_0,seed_0_m4,1718000160,1300.567890,BTC
seed_0,seed_0_m5,1718000200,1250.678901,USDT
seed_0_m0,seed_0_i0,1718000300,800.111111,BTC
seed_0_m1,seed_0_i0,1718000350,780.222222,BTC
seed_0_m2,seed_0_i1,1718000400,770.333333,ETH
seed_0_m3,seed_0_i1,1718000450,740.444444,USDT
seed_0_i0,seed_0_c0,1718000600,1500.555555,BTC
seed_0_i1,seed_0_c1,1718000700,1450.666666,ETH

seed_1,seed_1_m0,1718010000,2100.123456,BTC
seed_1,seed_1_m1,1718010040,2000.234567,USDT
seed_1,seed_1_m2,1718010080,1950.345678,ETH
seed_1,seed_1_m3,1718010120,1800.456789,BTC
seed_1,seed_1_m4,1718010160,1700.567890,USDT
seed_1,seed_1_m5,1718010200,1650.678901,ETH
seed_1_m0,seed_1_i0,1718010300,1000.111111,BTC
seed_1_m1,seed_1_i0,1718010350,980.222222,USDT
seed_1_m2,seed_1_i1,1718010400,970.333333,ETH
seed_1_m3,seed_1_i1,1718010450,940.444444,BTC
seed_1_i0,seed_1_c0,1718010600,1950.555555,BTC
seed_1_i1,seed_1_c1,1718010700,1900.666666,USDT

seed_2,seed_2_m0,1718020000,3100.123456,ETH
seed_2,seed_2_m1,1718020040,3000.234567,BTC
seed_2,seed_2_m2,1718020080,2950.345678,USDT
seed_2,seed_2_m3,1718020120,2800.456789,BTC
seed_2,seed_2_m4,1718020160,2700.567890,ETH
seed_2,seed_2_m5,1718020200,2650.678901,USDT
seed_2_m0,seed_2_i0,1718020300,1500.111111,ETH
seed_2_m1,seed_2_i0,1718020350,1480.222222,BTC
seed_2_m2,seed_2_i1,1718020400,1470.333333,USDT
seed_2_m3,seed_2_i1,1718020450,1440.444444,ETH
seed_2_i0,seed_2_c0,1718020600,2950.555555,BTC
seed_2_i1,seed_2_c1,1718020700,2900.666666,USDT

# noise edges connecting noise nodes and occasional mules/collectors
noise_0,noise_1,1718030000,2.5,USDT
noise_1,noise_2,1718030100,1.0,BTC
noise_2,noise_3,1718030200,0.75,ETH
noise_3,noise_4,1718030300,5.0,USDT
noise_4,noise_5,1718030400,10.0,BTC
noise_5,seed_0_m1,1718030500,3.2,USDT
seed_0_c0,noise_6,1718030600,50.0,BTC
noise_6,noise_7,1718030700,0.9,USDT
noise_7,seed_1_m3,1718030800,0.25,ETH
noise_8,noise_9,1718030900,0.1,USDT
noise_9,noise_0,1718031000,0.05,BTC
"""

readme_txt = """Synthetic test dataset for TraceFlow-AML
Generated for demo/smurfing detection.

Files created:
 - synthetic_small_nodes.csv : Wallet_ID,label (licit/illicit/unknown)
 - synthetic_small_edges.csv : Source_Wallet_ID,Dest_Wallet_ID,Timestamp (epoch),Amount,Token_Type
 - README.txt                : this file

Place files under: data/test/ and run your existing loader (src.loader.data_to_pyg) or the Streamlit frontend.
Notes:
 - The CSVs are intentionally small and include 3 "seed" illicit wallets each fanning-out to multiple mules, passing through intermediates, and converging to collectors.
 - Use these for smoke tests, frontend demos, and to try the explainability pipeline.
"""

out_dir = Path("data/test")
out_dir.mkdir(parents=True, exist_ok=True)

(out_dir / "synthetic_small_nodes.csv").write_text(nodes_csv.strip() + "\n", encoding="utf-8")
(out_dir / "synthetic_small_edges.csv").write_text(edges_csv.strip() + "\n", encoding="utf-8")
(out_dir / "README.txt").write_text(readme_txt, encoding="utf-8")

print("Wrote files to", out_dir.resolve())
print("Files:", [p.name for p in sorted(out_dir.iterdir())])
