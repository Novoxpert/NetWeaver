Usage Examples

Default (force update):
textpython data_pipeline.py --start 2020-01-01 --end 2025-10-20
This will force a fresh API fetch (force_update=True).
Explicit Force Update:
textpython data_pipeline.py --start 2020-01-01 --end 2025-10-20 --force-update
Same as above, explicitly setting force_update=True.
Disable Force Update:
textpython data_pipeline.py --start 2020-01-01 --end 2025-10-20 --no-force-update
This sets force_update=False, using existing data if available.




    python src/data_pipeline.py --start "2025-10-20 05:33:00" --end "2025-10-20 09:30:00"
    python src/data_pipeline.py --start 2020-01-01 --end 2025-10-20 --no-force-update