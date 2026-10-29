cmake_minimum_required(VERSION 3.16)
project(slam_demo_goal_arrow CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_AUTORCC ON)

find_package(gz-gui8 REQUIRED)
find_package(gz-rendering8 REQUIRED)
find_package(gz-transport13 REQUIRED)
find_package(gz-msgs10 REQUIRED)
find_package(gz-plugin2 REQUIRED COMPONENTS register)
find_package(Qt5 COMPONENTS Core Quick Qml REQUIRED)

# AUTOMOC 在這個環境認不出 GoalArrow.hh 要 moc（產生空的 mocs_compilation、載入時缺 vtable），改成明確呼叫 moc
qt5_wrap_cpp(MOC_SRCS GoalArrow.hh)
add_library(GoalArrow SHARED GoalArrow.cc ${MOC_SRCS} GoalArrow.qrc)
target_link_libraries(GoalArrow PRIVATE
  gz-gui8::gz-gui8
  gz-rendering8::gz-rendering8
  gz-transport13::gz-transport13
  gz-msgs10::gz-msgs10
  gz-plugin2::register
  Qt5::Core Qt5::Quick Qt5::Qml)
