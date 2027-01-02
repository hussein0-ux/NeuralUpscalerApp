# NeuralUpscalerApp


## Android compatibility and adaptive enhancement

Version 3.2 lowers the Android minimum to API 26 (Android 8.0) and removes the
application-level ARM64-only ABI filter. The app can therefore be packaged for
the ABIs supplied by its dependencies instead of being restricted by the app
module. Hardware-specific Qualcomm NPU acceleration remains optional and is
selected at runtime; devices without a compatible NPU can use the available
non-NPU inference path.

The video renderer currently requires OpenGL ES 3.0. The manifest deliberately
continues to declare that GPU feature as required: devices without GLES 3.0
cannot currently use this renderer, even though the Android OS minimum is 26.
This is a known hardware compatibility boundary, not an Android-version limit.

AI enhancement is enabled by default for new installs and can be disabled from
the settings panel. The preference persists between launches. The bundled
ArtCNN model now benchmarks descending input-size tiers (720p, 540p, 360p and
the model's 480x270 minimum) and selects the highest tier that meets the
current playback budget on the actual device. This is runtime benchmarking,
not a chipset whitelist. Severe thermal pressure continues to protect playback
by demoting enhancement.

The project can be built with Gradle 8.7 and JDK 17 using:

```sh
gradle assembleDebug --no-daemon
gradle testDebugUnitTest --no-daemon
```
