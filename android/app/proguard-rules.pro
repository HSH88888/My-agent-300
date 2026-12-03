# JNI 진입점 보존
-keep class com.hsh.myagent300.AgentEngine { *; }
-keepclasseswithmembernames class * { native <methods>; }
