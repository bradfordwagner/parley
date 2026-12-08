<!-- expect: Fixed the off-by-one in the pager. -->
Fixed the off-by-one in the pager. The loop now stops at the last page:

```python
for page in range(1, total + 1):
    yield fetch(page)
```

See `src/api/pager.py` line 40.
