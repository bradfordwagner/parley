<!-- expect: Here is the change to the retry limit. -->
Here is the change to the retry limit.

```diff
--- a/config/retry.yaml
+++ b/config/retry.yaml
@@ -1,3 +1,3 @@
-max_retries: 3
+max_retries: 5
```

Retries now cap at five.
