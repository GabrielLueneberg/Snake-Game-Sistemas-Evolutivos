cmake_minimum_required(VERSION 3.10)
project(SnakeGame)

set(CMAKE_CXX_STANDARD 17)

add_executable(main main.cpp)

# Threads: a população é avaliada em paralelo, usando vários núcleos
find_package(Threads REQUIRED)

if(WIN32)
    target_link_libraries(main PRIVATE raylib opengl32 gdi32 winmm Threads::Threads)
else()
    # Linux (ex.: treino na nuvem)
    target_link_libraries(main PRIVATE raylib GL m dl rt X11 Threads::Threads)
endif()

# Otimizacao: o treino roda ~10x mais rapido que sem ela (mesmo no preset Debug)
target_compile_options(main PRIVATE -O2)