# Live CIFAR-10 camera classification (Edge TPU, M7).
# Bundles the edgetpu model; std_lut.h is compiled in (tiny). For a RAW-trained
# model (no standardization) you can drop the LUT and feed camera bytes directly.

add_executable_m7(classify_cifar_cam
    classify_cifar_cam.cc
    DATA
    ${PROJECT_SOURCE_DIR}/models/F4_coral_mobilenet_int8_edgetpu.tflite
)

target_link_libraries(classify_cifar_cam
    libs_base-m7_freertos
)