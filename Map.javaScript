// 1. กำหนดพิกัดที่ต้องการวางโมเดล และมุมหมุน
const modelOrigin = [102.8333, 16.4333]; // [lng, lat] ตัวอย่างพิกัดขอนแก่น
const modelAltitude = 0;
const modelRotate = [Math.PI / 2, 0, 0];

const modelAsMercatorCoordinate = mapboxgl.MercatorCoordinate.fromLngLat(
    modelOrigin,
    modelAltitude
);

// 2. สร้างโครงสร้างสำหรับแปลงค่าตำแหน่งของ Three.js ให้ตรงกับ Mapbox
const modelTransform = {
    translateX: modelAsMercatorCoordinate.x,
    translateY: modelAsMercatorCoordinate.y,
    translateZ: modelAsMercatorCoordinate.z,
    rotateX: modelRotate[0],
    rotateY: modelRotate[1],
    rotateZ: modelRotate[2],
    scale: modelAsMercatorCoordinate.meterInMercatorCoordinateUnits()
};

const THREE = window.THREE;

// 3. สร้าง Custom Layer ใน Mapbox
const customLayer = {
    id: '3d-model',
    type: 'custom',
    renderingMode: '3d',
    onAdd: function (map, gl) {
        this.camera = new THREE.Camera();
        this.scene = new THREE.Scene();

        // สร้างแสงไฟให้โมเดลไม่มืด
        const directionalLight = new THREE.DirectionalLight(0xffffff);
        directionalLight.position.set(0, -70, 100).normalize();
        this.scene.add(directionalLight);

        // โดลดไฟล์โมเดล 3D (.gltf)
        const loader = new THREE.GLTFLoader();
        loader.load(
            '3D.glb', // ลิงก์ไฟล์โมเดลของคุณ
            (gltf) => {
                this.scene.add(gltf.scene);
            }
        );
        this.map = map;
        this.renderer = new THREE.WebGLRenderer({
            canvas: map.getCanvas(),
            context: gl,
            antialiasing: true
        });
        this.renderer.autoClear = false;
    },
    render: function (gl, matrix) {
        const rotationX = new THREE.Matrix4().makeRotationX(modelTransform.rotateX);
        const rotationY = new THREE.Matrix4().makeRotationY(modelTransform.rotateY);
        const rotationZ = new THREE.Matrix4().makeRotationZ(modelTransform.rotateZ);

        const m = new THREE.Matrix4().fromArray(matrix);
        const l = new THREE.Matrix4()
            .makeTranslation(
                modelTransform.translateX,
                modelTransform.translateY,
                modelTransform.z
            )
            .scale(
                new THREE.Vector3(
                    modelTransform.scale,
                    -modelTransform.scale,
                    modelTransform.scale
                )
            )
            .multiply(rotationX)
            .multiply(rotationY)
            .multiply(rotationZ);

        this.camera.projectionMatrix = m.multiply(l);
        this.renderer.resetState();
        this.renderer.render(this.scene, this.camera);
        this.map.triggerRepaint();
    }
};

// 4. แอด Layer เข้าไปในแผนที่เมื่อแผนที่โหลดเสร็จ
map.on('style.load', () => {
    map.addLayer(customLayer);
});