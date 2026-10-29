// 互動模式的 Gazebo 畫面工具（更新紀錄 053）：在 3D 畫面的地面上按住左鍵、往車頭方向拖、放開，
// 就發布一個導航目標（位置 = 按下的點，朝向 = 拖曳方向，只有 yaw，一定和地面平行）。
// 拖曳時把目標標記 goal_marker 移到箭頭的位置當預覽；放開時發布 gz.msgs.Pose 到 <topic>（預設 /sim/goal_arrow），
// run_nav_sim.sh 橋接給 nav/goal_marker.py 送 NavigateToPose。
#ifndef SLAM_DEMO_GOAL_ARROW_HH_
#define SLAM_DEMO_GOAL_ARROW_HH_

#include <chrono>
#include <string>

#include <gz/gui/Plugin.hh>
#include <gz/math/Vector2.hh>
#include <gz/math/Vector3.hh>
#include <gz/rendering/Camera.hh>
#include <gz/rendering/RayQuery.hh>
#include <gz/transport/Node.hh>

namespace slam_demo
{
class GoalArrow : public gz::gui::Plugin
{
  Q_OBJECT
  Q_PROPERTY(bool active READ Active WRITE SetActive NOTIFY ActiveChanged)
  Q_PROPERTY(QString status READ Status NOTIFY StatusChanged)

  public: GoalArrow();
  public: ~GoalArrow() override;
  public: void LoadConfig(const tinyxml2::XMLElement *_pluginElem) override;

  public: bool Active() const { return this->active; }
  public: Q_INVOKABLE void SetActive(bool _active);
  public: QString Status() const { return this->status; }
  signals: void ActiveChanged();
  signals: void StatusChanged();

  protected: bool eventFilter(QObject *_obj, QEvent *_event) override;

  // 在算繪執行緒處理滑鼠（射線查詢要在這裡做）
  private: void OnRender();
  private: bool FindCamera();
  private: bool Ground(const gz::math::Vector2i &_pos, gz::math::Vector3d &_out);
  private: void MoveMarker(double _x, double _y, double _yaw);
  private: void Finish();
  private: void SetStatus(const QString &_status);
  private: void BlockOrbit(bool _block);
  private: void HideReset();

  private: bool active{true};
  private: QString status;
  private: std::string topic{"/sim/goal_arrow"};
  private: std::string worldName{"slam_lab"};
  private: std::string markerName{"goal_marker"};
  private: bool hideReset{true};       // 藏起 Gazebo 的重置鈕
  private: double minDrag{0.15};       // 拖曳短於這個長度（公尺）當成普通點擊，不發目標

  private: gz::transport::Node node;
  private: gz::transport::Node::Publisher pub;
  private: gz::rendering::CameraPtr camera;
  private: gz::rendering::RayQueryPtr rayQuery;

  // 滑鼠事件（GUI 執行緒）→ 算繪執行緒
  private: bool pressPending{false};
  private: bool dragPending{false};
  private: bool releasePending{false};
  private: gz::math::Vector2i pressPos;
  private: gz::math::Vector2i dragPos;

  private: bool dragging{false};
  private: gz::math::Vector3d start;
  private: double yaw{0.0};
  private: double length{0.0};
  private: std::chrono::steady_clock::time_point lastPreview;
};
}  // namespace slam_demo

#endif
