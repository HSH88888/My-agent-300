// 루트 빌드 파일: AGP 만 사용한다(안드로이드X/Kotlin 의존 없음 → APK 슬림).
plugins {
    id("com.android.application") version "9.0.1" apply false
}
