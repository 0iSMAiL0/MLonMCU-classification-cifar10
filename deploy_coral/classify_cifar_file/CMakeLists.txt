# CIFAR-10 baked-batch classification sanity check (Edge TPU, M7).
#
# DATA bundles files into the board filesystem:
#   - the edgetpu model  -> /models/<name>
#   - cifar_test.bin      -> /examples/classify_cifar_file/cifar_test.bin
# Place the *_edgetpu.tflite under coralmicro/models/ first. To test a different
# model: change the model in DATA + kModelPath in the .cc, and regenerate the
# blob (gen_cifar_header.py / the bin generator) for that model's quant.

add_executable_m7(classify_cifar_file
    classify_cifar_file.cc
    DATA
    ${CMAKE_CURRENT_LIST_DIR}/cifar_test.bin
    ${PROJECT_SOURCE_DIR}/models/tiny_vgg_int8_edgetpu.tflite
)

target_link_libraries(classify_cifar_file
    libs_base-m7_freertos
)