plugins {
    id("com.android.application")
}

android {
    namespace = "com.hsh.myagent300"
    compileSdk = 36

    defaultConfig {
        applicationId = "com.hsh.myagent300"
        minSdk = 26
        targetSdk = 36
        versionCode = 6
        versionName = "1.0.5"
        // 순수 러스트 엔진은 arm64-v8a JNI .so 로 들어간다(모델 파일은 APK 에 넣지 않음).
        ndk {
            abiFilters += listOf("arm64-v8a")
        }
    }

    sourceSets["main"].jniLibs.srcDirs("src/main/jniLibs")

    // 로컬 릴리즈 서명 키(저장소에는 올리지 않는다: .gitignore 의 android/app/*.jks).
    signingConfigs {
        create("release") {
            storeFile = file("myagent300.jks")
            storePassword = "myagent300"
            keyAlias = "myagent300"
            keyPassword = "myagent300"
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
            proguardFiles(getDefaultProguardFile("proguard-android-optimize.txt"), "proguard-rules.pro")
            signingConfig = signingConfigs.getByName("release")
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    testOptions {
        unitTests {
            isReturnDefaultValues = true
            all { it.testLogging { events("passed", "failed", "skipped") } }
        }
    }

    lint {
        abortOnError = false
        checkReleaseBuilds = false
    }

    packaging {
        resources.excludes += "/META-INF/{AL2.0,LGPL2.1}"
    }
}

dependencies {
    testImplementation("junit:junit:4.13.2")
}
