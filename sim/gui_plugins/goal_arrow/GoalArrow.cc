#include "GoalArrow.hh"

#include <cmath>
#include <memory>

#include <QTimer>

#include <gz/common/MouseEvent.hh>
#include <gz/gui/Application.hh>
#include <gz/gui/GuiEvents.hh>
#include <gz/gui/MainWindow.hh>
#include <gz/msgs/boolean.pb.h>
#include <gz/msgs/pose.pb.h>
#include <gz/msgs/Utility.hh>
#include <gz/plugin/Register.hh>
#include <gz/rendering/RenderingIface.hh>
#include <gz/rendering/Scene.hh>
#include <gz/rendering/Utils.hh>

namespace slam_demo
{

GoalArrow::GoalArrow() = default;

GoalArrow::~GoalArrow() = default;

void GoalArrow::LoadConfig(const tinyxml2::XMLElement *_pluginElem)
{
  if (this->title.empty())
    this->title = "目標箭頭";
  if (_pluginElem)
  {
    auto text = [&](const char *_name, std::string &_out)
    {
      if (auto *elem = _pluginElem->FirstChildElement(_name); elem && elem->GetText())
        _out = elem->GetText();
    };
    text("topic", this->topic);
    text("world", this->worldName);
    text("marker", this->markerName);
    if (auto *elem = _pluginElem->FirstChildElement("min_drag"))
      elem->QueryDoubleText(&this->minDrag);
    if (auto *elem = _pluginElem->FirstChildElement("hide_reset"))
      elem->QueryBoolText(&this->hideReset);
  }
  if (this->hideReset)
  {
    // 藏起 WorldControl 的重置鈕：重置只把模擬器的車子瞬移回起點、時間歸零，VIO / 地圖 / Nav2 不會跟著重置，整次就壞掉
    // （arrow_user）。gz-gui 8 的 WorldControl 沒有 XML 設定可以關，直接改它 QML 的 showReset；外掛載入順序不一定，等一下再找
    QTimer::singleShot(2000, this, [this]() { this->HideReset(); });
  }
  this->pub = this->node.Advertise<gz::msgs::Pose>(this->topic);
  gz::gui::App()->findChild<gz::gui::MainWindow *>()->installEventFilter(this);
  this->SetStatus("在地面上按住左鍵、往車頭方向拖、放開");
}

void GoalArrow::HideReset()
{
  for (auto *plugin : gz::gui::App()->findChildren<gz::gui::Plugin *>())
  {
    auto *item = plugin->PluginItem();
    if (item && item->property("showReset").isValid())
      item->setProperty("showReset", false);
  }
}

void GoalArrow::SetActive(bool _active)
{
  if (_active == this->active)
    return;
  this->active = _active;
  if (!_active && this->dragging)
  {
    this->dragging = false;
    this->BlockOrbit(false);
  }
  emit this->ActiveChanged();
}

void GoalArrow::SetStatus(const QString &_status)
{
  this->status = _status;
  emit this->StatusChanged();
}

void GoalArrow::BlockOrbit(bool _block)
{
  gz::gui::events::BlockOrbit event(_block);
  gz::gui::App()->sendEvent(gz::gui::App()->findChild<gz::gui::MainWindow *>(), &event);
}

bool GoalArrow::eventFilter(QObject *_obj, QEvent *_event)
{
  using namespace gz::gui::events;
  if (_event->type() == Render::kType)
  {
    this->OnRender();
  }
  else if (this->active && _event->type() == MousePressOnScene::kType)
  {
    const auto &mouse = static_cast<MousePressOnScene *>(_event)->Mouse();
    if (mouse.Button() == gz::common::MouseEvent::LEFT)
    {
      this->pressPending = true;
      this->pressPos = mouse.Pos();
      // 拖曳時鏡頭不跟著平移；中鍵轉視角、滾輪縮放照常
      this->BlockOrbit(true);
    }
  }
  else if (this->active && _event->type() == DragOnScene::kType)
  {
    const auto &mouse = static_cast<DragOnScene *>(_event)->Mouse();
    if (mouse.Buttons() & gz::common::MouseEvent::LEFT)
    {
      this->dragPending = true;
      this->dragPos = mouse.Pos();
    }
  }
  else if (_event->type() == LeftClickOnScene::kType)
  {
    // 放開左鍵（有沒有拖曳都會收到）
    const auto &mouse = static_cast<LeftClickOnScene *>(_event)->Mouse();
    this->dragPos = mouse.Pos();
    this->releasePending = true;
  }
  else if (_event->type() == HoverOnScene::kType && (this->dragging || this->pressPending))
  {
    // 保險：沒收到放開事件就已經沒按鍵在移動 → 當作放開
    this->dragPos = static_cast<HoverOnScene *>(_event)->Mouse().Pos();
    this->releasePending = true;
  }
  return QObject::eventFilter(_obj, _event);
}

bool GoalArrow::FindCamera()
{
  if (this->camera)
    return true;
  auto scene = gz::rendering::sceneFromFirstRenderEngine();
  if (!scene)
    return false;
  for (unsigned int i = 0; i < scene->NodeCount(); ++i)
  {
    auto cam = std::dynamic_pointer_cast<gz::rendering::Camera>(scene->NodeByIndex(i));
    if (cam && cam->HasUserData("user-camera") && std::get<bool>(cam->UserData("user-camera")))
    {
      this->camera = cam;
      this->rayQuery = scene->CreateRayQuery();
      return true;
    }
  }
  return false;
}

bool GoalArrow::Ground(const gz::math::Vector2i &_pos, gz::math::Vector3d &_out)
{
  if (!this->FindCamera())
    return false;
  // 和 z = 0 平面的交點：箭頭只取地面上的兩點，所以一定和地面平行
  _out = gz::rendering::screenToPlane(_pos, this->camera, this->rayQuery);
  return std::isfinite(_out.X()) && std::isfinite(_out.Y()) && std::abs(_out.X()) < 1e3 && std::abs(_out.Y()) < 1e3;
}

void GoalArrow::OnRender()
{
  if (this->pressPending)
  {
    this->pressPending = false;
    this->dragging = this->Ground(this->pressPos, this->start);
    this->length = 0.0;
    if (!this->dragging)
      this->BlockOrbit(false);
  }
  if (this->dragPending && this->dragging)
  {
    this->dragPending = false;
    gz::math::Vector3d p;
    if (this->Ground(this->dragPos, p))
    {
      const double dx = p.X() - this->start.X(), dy = p.Y() - this->start.Y();
      this->length = std::hypot(dx, dy);
      if (this->length >= this->minDrag)
      {
        this->yaw = std::atan2(dy, dx);
        const auto now = std::chrono::steady_clock::now();
        if (now - this->lastPreview > std::chrono::milliseconds(80))
        {
          this->lastPreview = now;
          this->MoveMarker(this->start.X(), this->start.Y(), this->yaw);
        }
      }
    }
  }
  if (this->releasePending)
  {
    this->releasePending = false;
    this->dragPending = false;
    if (this->dragging)
      this->Finish();
  }
}

void GoalArrow::Finish()
{
  this->dragging = false;
  this->BlockOrbit(false);
  gz::math::Vector3d p;
  if (this->Ground(this->dragPos, p))
  {
    const double dx = p.X() - this->start.X(), dy = p.Y() - this->start.Y();
    if (std::hypot(dx, dy) >= this->minDrag)
    {
      this->length = std::hypot(dx, dy);
      this->yaw = std::atan2(dy, dx);
    }
  }
  if (this->length < this->minDrag)
  {
    this->SetStatus("拖太短（要拖出方向），沒有送出");
    return;
  }
  this->MoveMarker(this->start.X(), this->start.Y(), this->yaw);
  gz::msgs::Pose msg;
  msg.set_name(this->markerName);
  msg.mutable_position()->set_x(this->start.X());
  msg.mutable_position()->set_y(this->start.Y());
  msg.mutable_orientation()->set_z(std::sin(this->yaw / 2));
  msg.mutable_orientation()->set_w(std::cos(this->yaw / 2));
  this->pub.Publish(msg);
  this->SetStatus(QString("已送出目標 (%1, %2)、朝向 %3°")
                      .arg(this->start.X(), 0, 'f', 2)
                      .arg(this->start.Y(), 0, 'f', 2)
                      .arg(this->yaw * 180.0 / M_PI, 0, 'f', 0));
}

void GoalArrow::MoveMarker(double _x, double _y, double _yaw)
{
  gz::msgs::Pose req;
  req.set_name(this->markerName);
  req.mutable_position()->set_x(_x);
  req.mutable_position()->set_y(_y);
  req.mutable_position()->set_z(0.004);
  req.mutable_orientation()->set_z(std::sin(_yaw / 2));
  req.mutable_orientation()->set_w(std::cos(_yaw / 2));
  std::function<void(const gz::msgs::Boolean &, const bool)> cb = [](const gz::msgs::Boolean &, const bool) {};
  this->node.Request("/world/" + this->worldName + "/set_pose", req, cb);
}

}  // namespace slam_demo

GZ_ADD_PLUGIN(slam_demo::GoalArrow, gz::gui::Plugin)
