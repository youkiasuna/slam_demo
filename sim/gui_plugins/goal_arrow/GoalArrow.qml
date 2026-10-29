import QtQuick 2.9
import QtQuick.Controls 2.2
import QtQuick.Layouts 1.3

ColumnLayout {
  Layout.minimumWidth: 280
  Layout.minimumHeight: 110
  anchors.fill: parent
  anchors.margins: 10

  CheckBox {
    text: "拉箭頭設定目標（左鍵）"
    checked: GoalArrow.active
    onToggled: GoalArrow.SetActive(checked)
  }
  Label {
    Layout.fillWidth: true
    wrapMode: Text.WordWrap
    text: GoalArrow.status
  }
  Label {
    Layout.fillWidth: true
    wrapMode: Text.WordWrap
    color: "#666666"
    text: "中鍵拖曳轉視角、滾輪縮放；要用左鍵平移畫面先取消勾選"
  }
  Item {
    Layout.fillHeight: true
  }
}
