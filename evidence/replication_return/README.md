# Fixed-cutoff replication on the 5080

Run `python -B replay.py --output report.json --incidents incidents.json` with Python 3.10 or later and NumPy. The numerical archive contains 577 calibration rows from [the first run](../platform_return/) followed by 1,692 fresh trajectories using the third human instructions for those deployment games. Game order, room labels, search width and the rule for learning the threshold were fixed in advance. Each policy pays for calibration once. The two runs share games and calibration and must be read separately.

Search and progress use the same interpreter and strict score cutoff of 0.097726939 in nonrepeated states. Search completed 1,160 games and progress completed 1,139. The 47 gains and 26 reversals give a difference of 1.24 percentage points with a paired 108-room interval of 0.057 to 2.51. Search lost 7 reference successes among 1,530 opportunities. Progress lost 6. The cap allowed 7. Permissive late return completed 1,161 games but lost 11 reference successes.

After exhaustive calibration, search saved 471 Qwen calls, 255 Flash calls, 407 actions and USD 0.00733 at the uncached peak price. The four cost intervals include zero. At recorded rates with caching, search cost USD 0.00506 more. On the 956 games outside the earlier development sample it gained 13 completions but cost USD 0.07061 more at peak rates when bearing calibration alone.

The exported report reproduces the archived selections, charges, subgroup results, room resampling and joint criterion after replacing game identifiers with one-based record positions. No requests needed transport recovery. The [matched analysis](../quantity_search/) examines repeated instructions and links the results by game.
