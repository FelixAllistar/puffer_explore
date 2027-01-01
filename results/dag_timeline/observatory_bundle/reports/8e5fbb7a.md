
================================================================================
NETHACK MASTERY AUTOPSY  |  N=256 episodes  |  12.45s  |  33042 dec/s
Model: checkpoints/nethack/sweep_1798719766835_0042/0000000588251136.bin  |  envs=256 bufs=2 threads=16  |  VRAM=5359/15840 MiB
Protocol: pool=0 verb_eps=0 multi_role=1 valk=0 mask_s20=0 mask_run=0 seed=73
================================================================================

=== 1. MASTERY (0..100) & CORE DISTRIBUTIONS ===
  Metric                     Mean     Std |     p25     p50     p75     p90     p95      Max
  Mastery Total (/100)     16.267   6.471 |   12.74   16.72   19.90   24.05   27.92    40.71
    5d   Explore (/5)       1.855   0.705 |    1.46    1.88    2.29    2.92    2.97     4.17
    35m  Ready   (/35)     11.390   3.980 |   10.00   12.08   13.12   15.00   17.50    25.00
    15dx Depth*XL(/15)      2.127   1.310 |    1.25    2.01    2.68    3.75    4.69     8.93
    10ma Armor   (/10)      0.684   0.899 |    0.00    0.43    0.95    1.76    2.66     5.00
    mB   Branch  (/15)      0.212   0.237 |    0.00    0.21    0.36    0.43    0.57     1.25
    10gx Deep    (/10)      0.000   0.000 |    0.00    0.00    0.00    0.00    0.00     0.00
    B    RawBranch(/15)     0.633   0.642 |    0.00    1.00    1.00    1.00    1.00     3.00
  BALROG Progress           0.142   0.095 |    0.07    0.13    0.21    0.31    0.31     0.39
  Raw Score              3584.234 4636.033 | 1342.00 2331.00 4056.00 7092.00 11564.25 54543.00
  Max Depth                 9.902   3.386 |    8.00   10.00   12.00   15.00   15.25    21.00
  Max Main Depth            9.883   3.416 |    8.00   10.00   12.00   15.00   15.25    21.00
  Max XL                    5.875   1.586 |    5.00    6.00    7.00    8.00    9.00    11.00
  Best (Min) AC             2.824   3.864 |    1.00    3.00    6.00    7.00    8.00    10.00
  Distinct Floors          10.383   3.438 |    8.00   10.00   12.25   15.00   16.00    20.00
  Episode Decisions      1606.359 917.506 | 1007.50 1386.50 2029.50 2797.00 3400.25  7090.00
  Game Turns             4508.348 2296.778 | 3168.00 4027.00 5282.25 7268.50 9164.50 18349.00
  Discoveries              10.527   4.792 |    7.00   10.00   14.00   17.00   19.00    27.00

=== 2. READINESS-COUPLING DIAGNOSIS (d vs x) ===
  Mean (d - x) gap     : +0.0227  (positive = stair-rushing underleveled)
  Coupling loss 35|d-x|: 2.39 pts/ep  |  Armor gap 10m(1-a): 2.57  |  Branch gap m(15-B): 4.67
  Cohorts: Stair-rush (>0.10)= 19.9% (severe >0.25:   0.4%) | Balanced= 73.0% | Shallow-farm (<-0.10)=  7.0% (severe:   0.8%)
  Jump-quarantined eps : 46 / 256 (17.97%)

=== 3. DUNGEON & BRANCH FUNNEL (Special Milestones + 32 School Stages) ===
  Depth Reach : D5= 94.1%  D10= 56.2%  D15= 10.9%  D20=  0.4%  D25=  0.0%
  Specials    : Mines= 54.7%  Minetown=  0.4%  Sokoban=  3.9% (All4= 0.0%)  Medusa= 0.0%  Castle= 0.0%  Valley= 0.0%  Gehennom= 0.0%  Asc= 0.0%
  Stage      Reach  Reach%  Ready% |   ArrT ArrXL  ArrAC ArrHP%  Steps/ep
  D1           256  100.0%  100.0% |      1   1.0   +6.8   100%     136.5
  D2           254   99.2%   99.6% |    423   1.3   +6.4    97%     158.1
  D3           248   96.9%   99.2% |    949   2.2   +5.9    97%     147.9
  D4           247   96.5%   97.6% |   1374   2.7   +5.6    95%     132.4
  D5           239   93.4%   97.5% |   1753   3.4   +5.4    95%     143.7
  D6           228   89.1%   95.6% |   2114   3.9   +5.0    90%     144.2
  D7           212   82.8%   94.8% |   2475   4.3   +4.5    90%     135.8
  D8           194   75.8%   92.8% |   2829   4.7   +4.3    89%     119.2
  D9-11        170   66.4%   88.2% |   3106   5.2   +3.9    89%     291.1
  D12-15        70   27.3%   70.0% |   4048   6.2   +3.3    87%     152.9
  D16-20        13    5.1%   38.5% |   5365   7.6   +2.8    80%      26.6
  D21-24         1    0.4%    0.0% |   8456  10.0   +2.0   100%       0.5
  M1           140   54.7%   96.4% |   1248   2.7   +5.7    96%       3.6
  M2             2    0.8%  100.0% |   1406   3.5   +5.0   100%       1.7
  M3-4           1    0.4%  100.0% |   2681   5.0   +3.0   100%       0.0
  S1            10    3.9%   80.0% |   4021   5.6   +4.0    87%       0.1
  Q1            10    3.9%   80.0% |   5545   7.0   +3.4    91%      12.0

=== 4. ARRIVAL AUTOPSY: CLEARED vs DIED HERE vs RETREATED ===
  [Main D5] entered=240 (93.8%) | cleared=95.8% died_here=4.2% retreated/other=0.0%
    CLEARED     n= 230 | XL= 3.3 (def=-0.3) AC= +5.3 HP=  95% Weak= 0.4% Burd= 0.4% Food= 8.7 Heal=0.55 Unid= 1.0 Pray=  78% Disc= 0.1 Enh= 0.0 T= 1740
    DIED HERE   n=  10 | XL= 3.4 (def=-0.4) AC= +6.4 HP=  87% Weak= 0.0% Burd= 0.0% Food= 6.3 Heal=1.40 Unid= 1.3 Pray=  70% Disc= 0.2 Enh= 0.1 T= 2000
    RETREATED   n=   0
  [Main D10] entered=144 (56.2%) | cleared=74.3% died_here=16.7% retreated/other=9.0%
    CLEARED     n= 107 | XL= 5.6 (def=-0.6) AC= +3.5 HP=  86% Weak= 0.0% Burd= 0.0% Food= 7.3 Heal=0.27 Unid= 1.9 Pray=  78% Disc= 0.9 Enh= 0.9 T= 3399
    DIED HERE   n=  24 | XL= 5.5 (def=-0.5) AC= +4.2 HP=  89% Weak= 0.0% Burd= 0.0% Food= 6.0 Heal=0.17 Unid= 2.0 Pray=  75% Disc= 1.2 Enh= 1.0 T= 3468
    RETREATED   n=  13 | XL= 5.4 (def=-0.4) AC= +3.3 HP=  84% Weak= 0.0% Burd= 0.0% Food= 8.2 Heal=0.15 Unid= 2.5 Pray=  69% Disc= 0.4 Enh= 0.8 T= 3175
  [Mines M1] entered=140 (54.7%) | cleared=1.4% died_here=0.0% retreated/other=98.6%
    CLEARED     n=   2 | XL= 2.5 (def=+0.0) AC= +5.0 HP= 100% Weak= 0.0% Burd= 0.0% Food= 4.0 Heal=3.00 Unid= 0.5 Pray=  50% Disc= 0.0 Enh= 0.0 T=  873
    DIED HERE   n=   0
    RETREATED   n= 138 | XL= 2.7 (def=-0.3) AC= +5.7 HP=  96% Weak= 0.0% Burd= 0.0% Food= 8.3 Heal=0.58 Unid= 0.7 Pray=  80% Disc= 0.1 Enh= 0.0 T= 1253
  [Minetown] entered=1 (0.4%) | cleared=0.0% died_here=0.0% retreated/other=100.0%
    CLEARED     n=   0
    DIED HERE   n=   0
    RETREATED   n=   1 | XL= 5.0 (def=-1.0) AC= +3.0 HP= 100% Weak= 0.0% Burd= 0.0% Food= 3.0 Heal=3.00 Unid= 0.0 Pray=   0% Disc= 1.0 Enh= 1.0 T= 2681
  [Sokoban S1] entered=10 (3.9%) | cleared=0.0% died_here=0.0% retreated/other=100.0%
    CLEARED     n=   0
    DIED HERE   n=   0
    RETREATED   n=  10 | XL= 5.6 (def=-1.6) AC= +4.0 HP=  87% Weak= 0.0% Burd=10.0% Food= 6.8 Heal=0.00 Unid= 1.9 Pray=  90% Disc= 0.8 Enh= 1.2 T= 4021

=== 5. PER-ROLE MASTERY & SURVIVAL (All 13 Roles) ===
  Role     N |    Mast     p50     p95     Max |   BALR  Score  MaxD    XL MinAC |  D10% Mine% Soko% | Comb% Star% Weak%
  Arc     25 |   17.07   17.25   22.50   24.25 |  0.197   2688  11.6   5.8  +4.7 |   84%   52%   24% |   80%    4%    8%
  Bar     19 |   21.42   21.04   31.13   32.67 |  0.216   7641  12.5   7.2  +3.7 |   74%   47%    5% |  100%    0%   16%
  Cav     14 |   15.66   16.09   24.79   27.67 |  0.141   3514   9.9   5.8  +4.1 |   43%   57%    0% |   93%    0%   29%
  Hea     15 |   13.77   12.99   22.56   26.51 |  0.093   2113   8.3   5.4  +1.7 |   27%   73%    0% |  100%    0%    7%
  Kni     26 |   16.37   16.89   26.98   30.57 |  0.124   3522   9.5   6.0  +1.2 |   50%   65%    4% |   96%    0%    8%
  Mon     23 |   20.51   19.90   31.10   40.71 |  0.191   6858  11.6   6.7  -1.7 |   83%   30%    4% |   96%    0%    4%
  Pri     22 |   13.25   13.70   25.88   27.77 |  0.102   2391   8.0   5.1  +2.1 |   36%   59%    0% |  100%    0%   14%
  Ran     15 |   13.72   13.77   20.19   21.18 |  0.100   2195   8.7   5.3  +4.7 |   40%   67%    0% |   93%    0%    0%
  Rog     27 |   17.10   17.34   23.88   27.31 |  0.155   3269  10.3   6.1  +2.3 |   56%   67%    0% |   93%    0%    0%
  Sam     17 |   17.27   17.53   27.19   30.77 |  0.147   4340  10.2   6.2  +1.9 |   71%   53%    0% |  100%    0%   18%
  Tou     21 |   11.51   12.99   17.93   20.16 |  0.087   1234   7.9   4.6  +5.8 |   38%   38%    0% |  100%    0%    0%
  Val     14 |   17.52   18.09   26.40   30.39 |  0.146   4081  10.1   6.4  +1.8 |   64%   57%    7% |   79%    0%   14%
  Wiz     18 |   14.87   15.02   19.78   22.23 |  0.114   2465   9.2   5.7  +5.7 |   50%   50%    0% |   89%    0%   11%

=== 6. DEATH AUTOPSY BY DEPTH BAND & BRANCH ===
  Zone           Dead  %All  D/1kD | Comb% Star%  Oth% Weak% |  KMLv   K-XL    AC   HP% | Food% Heal% Unid% Pray%
  Main D1-2         9  3.5%   0.12 |  100%    0%    0%   44% |   1.8   -2.9  +4.1   53% |   89%   22%   22%   67%
  Main D3-4        12  4.7%   0.17 |  100%    0%    0%   17% |   2.2   -1.4  +5.2   39% |   83%    0%   50%   42%
  Main D5-7        51 19.9%   0.47 |   92%    0%    8%    8% |   2.4   -2.3  +5.3   34% |   82%    6%   65%   41%
  Main D8-10       96 37.5%   1.05 |   94%    0%    6%    6% |   3.4   -2.3  +4.5   30% |   82%    1%   81%   36%
  Main D11-15      76 29.7%   1.45 |   93%    1%    5%    9% |   4.8   -1.8  +3.9   31% |   82%    8%   57%   43%
  Main D16-20       7  2.7%   1.03 |  100%    0%    0%    0% |   5.3   -3.1  +6.3   20% |   57%   14%   71%   43%
  Main D21-25       1  0.4%   8.55 |  100%    0%    0%    0% |   4.0   -7.0  +5.0   14% |  100%    0%    0%    0%
  Mines             1  0.4%   0.73 |  100%    0%    0%    0% |   2.0   -4.0  +1.0   91% |  100%  100%  100%  100%
  Quest             3  1.2%   0.98 |   67%    0%   33%    0% |   5.5   -3.0  +4.7   34% |   67%    0%  100%   67%

=== 7. TOP 20 EXACT KILLERS (from engine nle_killer_name) ===
  Killer                             Count   %Eps | Depth HeroXL HeroAC  MLev
  blast of frost                        15   5.9% |  10.1    5.8   +4.1   0.0
  soldier ant                           12   4.7% |  10.3    6.3   +3.9   3.0
  Woodland-elf                          11   4.3% |   9.5    6.0   +3.7   4.0
  leocrotta                              9   3.5% |  11.4    6.4   +4.3   6.0
  Grey-elf                               8   3.1% |  11.2    5.9   +4.9   6.0
  rothe                                  6   2.3% |   5.7    4.8   +5.0   2.0
  killer bee                             6   2.3% |   6.3    5.7   +4.3   0.5
  an orcish arrow                        5   2.0% |   7.0    5.4   +3.8   0.0
  Green-elf                              5   2.0% |   9.8    6.2   +2.4   5.0
  werejackal                             4   1.6% |   6.2    4.2   +8.2   2.0
  werewolf                               4   1.6% |   8.5    5.2   +4.2   5.0
  hill orc                               4   1.6% |   7.2    6.0   +7.5   2.0
  horse                                  4   1.6% |  13.0    7.2   +1.0   5.0
  magic missile                          3   1.2% |   6.0    3.7   +3.3   0.0
  giant bat                              3   1.2% |   5.0    4.7   +7.0   2.0
  hobgoblin                              3   1.2% |   6.7    4.3   +3.7   1.0
  kitten                                 3   1.2% |   6.0    4.7   +5.0   2.0
  giant ant                              3   1.2% |   7.3    4.3   +6.0   2.0
  Elvenking                              3   1.2% |   9.7    5.7   +3.3   9.0
  bolt of cold                           3   1.2% |   9.3    5.3   +5.7   0.0

=== 8. ACTION VERB AUDIT (All 26 Verbs) ===
  Verb         Selected   %All   PerEp |  Turn% ZeroT%   Bad%
  MOVE            73850 17.96%   288.5 |  86.4%  13.5%   0.0%
  RUN            205397 49.95%   802.3 |  91.3%   8.7%   0.0%
  DOWN             3026  0.74%    11.8 |  91.4%   8.6%   0.0%
  UP               1217  0.30%     4.8 |  89.6%  10.3%   0.0%
  KICK             3766  0.92%    14.7 |  91.4%   8.6%   0.0%
  SEARCH          53204 12.94%   207.8 |  88.2%  11.8%   0.0%
  ELBERETH        21595  5.25%    84.4 |  90.2%   9.4%   0.0%
  WEAR             2365  0.58%     9.2 |  95.3%   4.7%   2.7%
  EAT              3175  0.77%    12.4 |  93.6%   6.3%   0.0%
  QUAFF             350  0.09%     1.4 |  83.4%  14.0%   0.0%
  PRAY              768  0.19%     3.0 |  92.6%   1.2%   0.0%
  THROW            9188  2.23%    35.9 |  94.9%   5.1%   0.0%
  ZAP                41  0.01%     0.2 |  80.5%  19.5%   0.0%
  SEARCH20        16875  4.10%    65.9 |  99.7%   0.2%   0.0%
  PICKUP           6855  1.67%    26.8 |  91.5%   8.5%   0.0%
  TAKEOFF           171  0.04%     0.7 |  77.8%  22.2%   6.4%
  PUTON              45  0.01%     0.2 |  91.1%   8.9%   0.0%
  REMOVE             18  0.00%     0.1 |  77.8%  22.2%   0.0%
  WIELD             653  0.16%     2.6 |  86.2%  13.6%   0.0%
  APPLY            1447  0.35%     5.7 |  87.5%  12.1%   0.0%
  READ             1385  0.34%     5.4 |  90.8%   8.7%   0.0%
  DROP             4199  1.02%    16.4 |  88.2%  11.8%   0.0%
  TIP                 1  0.00%     0.0 | 100.0%   0.0%   0.0%
  ENGRAVE_ID         13  0.00%     0.1 |  76.9%  23.1%   0.0%
  CAST             1624  0.39%     6.3 |  90.1%   9.9%   0.0%

=== 9. DETERMINISTIC HERO LEADERBOARDS (Saved to results/r28_t42_zt1_256/heroes/*.nhtape) ===
  [mastery]
    #1 ep=169  seed=71f1f1d4ce980385 Mon Mast=40.71 BALR=0.393 D=21 XL=11 AC= +1 M=1 S=0 Sc=54543 steps= 3395 how=Combat/Died (Woodland-elf)
    #2 ep=132  seed=a92d4e8a72a6344c Bar Mast=32.67 BALR=0.340 D=17 XL= 9 AC= -3 M=1 S=0 Sc=19244 steps= 3276 how=Combat/Died (hallucinogen-distorted sergeant)
    #3 ep=149  seed=86e6b7951c608613 Mon Mast=31.18 BALR=0.292 D=14 XL= 9 AC= -7 M=1 S=0 Sc=11473 steps= 3616 how=Combat/Died (ochre jelly)
  [deepest]
    #1 ep=169  seed=71f1f1d4ce980385 Mon Mast=40.71 BALR=0.393 D=21 XL=11 AC= +1 M=1 S=0 Sc=54543 steps= 3395 how=Combat/Died (Woodland-elf)
    #2 ep=168  seed=e9966f076d4f365c Bar Mast=29.61 BALR=0.353 D=18 XL= 9 AC= +6 M=0 S=0 Sc=12155 steps= 2399 how=Combat/Died (lieutenant)
    #3 ep=190  seed=0bb399b747cc503d Kni Mast=28.35 BALR=0.353 D=18 XL= 8 AC= -1 M=0 S=0 Sc=10156 steps= 2756 how=Combat/Died (sergeant)
  [sokoban]
    #1 ep=222  seed=01b969167aa6183b Bar Mast=30.96 BALR=0.309 D=15 XL= 9 AC= +0 M=0 S=1 Sc=17046 steps= 3390 how=Combat/Died (death ray)
    #2 ep=249  seed=4020ff7f99c86b29 Kni Mast=22.88 BALR=0.161 D=11 XL= 9 AC= +0 M=1 S=1 Sc=12430 steps= 4131 how=Combat/Died (troll)
    #3 ep=88   seed=98d2848e685e5be6 Mon Mast=22.71 BALR=0.126 D=10 XL= 9 AC=-12 M=0 S=1 Sc=14815 steps= 4584 how=Combat/Died (soldier ant)
  [mines]
    #1 ep=158  seed=6931b9e1122a75b2 Hea Mast=12.76 BALR=0.048 D= 7 XL= 6 AC= +1 M=3 S=0 Sc= 1710 steps= 1434 how=Combat/Died (hill orc)
    #2 ep=49   seed=1882c195e4347c74 Bar Mast=28.49 BALR=0.309 D=15 XL= 9 AC= +6 M=2 S=0 Sc=18842 steps= 2856 how=Combat/Died (forest centaur)
    #3 ep=169  seed=71f1f1d4ce980385 Mon Mast=40.71 BALR=0.393 D=21 XL=11 AC= +1 M=1 S=0 Sc=54543 steps= 3395 how=Combat/Died (Woodland-elf)
  [score]
    #1 ep=169  seed=71f1f1d4ce980385 Mon Mast=40.71 BALR=0.393 D=21 XL=11 AC= +1 M=1 S=0 Sc=54543 steps= 3395 how=Combat/Died (Woodland-elf)
    #2 ep=132  seed=a92d4e8a72a6344c Bar Mast=32.67 BALR=0.340 D=17 XL= 9 AC= -3 M=1 S=0 Sc=19244 steps= 3276 how=Combat/Died (hallucinogen-distorted sergeant)
    #3 ep=49   seed=1882c195e4347c74 Bar Mast=28.49 BALR=0.309 D=15 XL= 9 AC= +6 M=2 S=0 Sc=18842 steps= 2856 how=Combat/Died (forest centaur)
