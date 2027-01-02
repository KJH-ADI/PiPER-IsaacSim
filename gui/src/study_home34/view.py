"""Offline comparison only. No device or application state is imported."""
import sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent))
from env import W,G,C,cv2
from core import GEO,HOME,np,CONFIG,OPEN_MM
from scene3d import View

class Compare(W.QWidget):
    def __init__(self):
        super().__init__()
        self.rows=json.loads((here/'comparison.json').read_text())
        self.setWindowTitle('PiPER 3.4  ·  준비 자세 비교  /  오프라인')
        root=W.QVBoxLayout(self)
        root.setContentsMargins(22,18,22,18)
        root.setSpacing(14)
        title=W.QLabel("준비 자세 비교     /     실물 송신 없음")
        title.setObjectName("title")
        root.addWidget(title)
        self.choices=W.QComboBox()
        for i,r in enumerate(self.rows):
            self.choices.addItem(('기존 자세' if not i else f'후보 {i}')+
                                 '      J2  %+.0f°      J3  %+.0f°      J5  %+.0f°'%tuple(np.array(r['q'])[[1,2,4]]))
        root.addWidget(self.choices)
        layout=W.QHBoxLayout()
        root.addLayout(layout)
        self.view=View(GEO[3])
        self.view.setMinimumSize(510,420)
        self.view.angle=-1.13
        self.view.elev=.38
        self.view.zoom=1.04
        layout.addWidget(self.view)
        self.image=W.QLabel()
        self.image.setFixedSize(560,420)
        layout.addWidget(self.image)
        self.info=W.QLabel()
        self.info.setObjectName('accent')
        root.addWidget(self.info)
        root.addWidget(W.QLabel('오른쪽은 카메라 투영 예상도입니다. 점 9개는 작업 기준점이며 아래 음영은 그리퍼 가림을 보수적으로 잡은 영역입니다.'))
        root.addWidget(W.QLabel('기존 자세에서 출발하는 순간의 관절 경계 문제는 남아 있습니다. 실물 기본 자세는 변경하지 않았습니다.'))
        self.choices.currentIndexChanged.connect(self.choose)
        self.choices.setCurrentIndex(3)
    def choose(self,i):
        r=self.rows[i]
        self.view.q=np.array(r['q'])
        self.view.width_mm=OPEN_MM
        self.view.update()
        pix=G.QPixmap(640,480)
        pix.fill(G.QColor('#182737'))
        p=G.QPainter(pix)
        p.setRenderHint(G.QPainter.Antialiasing)
        p.fillRect(0,357,640,123,G.QColor('#512d36'))
        p.setPen(G.QColor('#ffb7ad'))
        p.drawText(16,463,'그리퍼 주의 영역')
        hull=cv2.convexHull(np.array(r['uv'],np.float32)).reshape(-1,2)
        p.setPen(G.QPen(G.QColor('#51e5ba'),2))
        p.setBrush(G.QColor(60,207,182,35))
        p.drawPolygon(G.QPolygonF([C.QPointF(float(x),float(y)) for x,y in hull]))
        T=GEO[1](self.view.q)@GEO[2]
        k=np.array(CONFIG['fx_fy_cx_cy'])
        for j,(x,y) in enumerate(CONFIG['tape_xy_mm'],1):
            v=(np.array([x/1000,y/1000,.016])-T[:3,3])@T[:3,:3]
            a,b=np.rint(v[:2]/v[2]*k[:2]+k[2:]).astype(int).tolist()
            p.drawEllipse(C.QPoint(a,b),5,5)
            p.drawText(a+9,b+5,str(j))
        p.drawText(16,28,'작업 영역 예상 범위  ·  640 × 480')
        p.end()
        self.image.setPixmap(pix.scaled(560,420,C.Qt.KeepAspectRatio,C.Qt.SmoothTransformation))
        n=sum(s=='ok' for _,s in r['cases'])
        self.info.setText(f"J2·J3 최소 여유  {r['margin']:.0f}°      |      화면 경계·가림선 여유  {r['clear_px']:+.1f} px      |      접근·복귀 모델 검사  {n}/{len(r['cases'])}")
if __name__=='__main__':
    app=W.QApplication([])
    app.setStyle('Fusion')
    app.setStyleSheet((here.parent/'style.qss').read_text())
    w=Compare()
    w.show()
    if '--test' in sys.argv:
        for i in (0,1,2,3):
            w.choices.setCurrentIndex(i)
            app.processEvents()
            assert np.array_equal(w.view.q,w.rows[i]['q'])
        w.grab().scaledToWidth(720).save('/tmp/pose34.png')
    else:
        sys.exit(app.exec_())
