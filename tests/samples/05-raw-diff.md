<!-- expect: Applied the patch. -->
diff --git a/app/main.go b/app/main.go
index 3f2a1b0..8c9d4e2 100644
--- a/app/main.go
+++ b/app/main.go
@@ -10,7 +10,7 @@ func main() {
-	port := 8080
+	port := 9090
Applied the patch. The server now listens on 9090.
