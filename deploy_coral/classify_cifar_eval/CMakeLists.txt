# CIFAR-10 full-test-set eval over USB serial (Edge TPU, M7).
# The host (run_coral_eval.py) streams preprocessed int8 images; the board
# classifies each on the TPU and replies pred + time. Only the model is bundled.
# To eval a different model: change the model in DATA + kModelPath, rebuild,
# and pass --model to run_coral_eval.py so it uses that model's input quant.

add_executable_m7(classify_cifar_eval
    classify_cifar_eval.cc
    DATA
    ${PROJECT_SOURCE_DIR}/models/F4_coral_mobilenet_int8_edgetpu.tflite
)

target_link_libraries(classify_cifar_eval
    libs_base-m7_freertos
)