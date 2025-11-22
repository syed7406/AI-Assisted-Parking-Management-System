-- ======================================================
-- DATABASE: AI_ASSISTED_PARKING_MANAGEMENT_SYSTEM v5.0
-- DEVELOPED BY: SAURABH R & SYED ABDUL HAMEED
-- FEATURES: Dynamic Car Registration, Guest Parking
-- ======================================================

DROP DATABASE IF EXISTS ParkingManagement;
CREATE DATABASE ParkingManagement;
USE ParkingManagement;

-- ======================================================
-- TABLE 1: OWNER (Now supports guest owners)
-- ======================================================
CREATE TABLE Owner (
    OwnerID INT PRIMARY KEY AUTO_INCREMENT,
    Name VARCHAR(100) NOT NULL,
    ContactNo VARCHAR(15) NOT NULL,
    Email VARCHAR(100),
    Identity VARCHAR(50),
    Address VARCHAR(255),
    MembershipType VARCHAR(20) DEFAULT 'Regular' CHECK (MembershipType IN ('Regular', 'Premium', 'VIP', 'Guest')),
    IsGuest BOOLEAN DEFAULT FALSE,
    CreatedAt DATETIME DEFAULT CURRENT_TIMESTAMP,
    INDEX idx_contact (ContactNo),
    INDEX idx_membership (MembershipType)
);

-- ======================================================
-- TABLE 2: CAR (Enhanced with more flexibility)
-- ======================================================
CREATE TABLE Car (
    CarID INT PRIMARY KEY AUTO_INCREMENT,
    NumberPlate VARCHAR(20) UNIQUE NOT NULL,
    Brand VARCHAR(50) DEFAULT 'Unknown',
    Model VARCHAR(50) DEFAULT 'Unknown',
    Colour VARCHAR(30) DEFAULT 'Unknown',
    VehicleType VARCHAR(20) DEFAULT 'Sedan' CHECK (VehicleType IN ('Sedan', 'SUV', 'Hatchback', 'EV', 'Truck', 'Motorcycle', 'Other')),
    OwnerID INT,
    IsGuest BOOLEAN DEFAULT FALSE,
    CreatedAt DATETIME DEFAULT CURRENT_TIMESTAMP,
    LastParked DATETIME,
    FOREIGN KEY (OwnerID) REFERENCES Owner(OwnerID)
        ON UPDATE CASCADE
        ON DELETE SET NULL,
    INDEX idx_plate (NumberPlate),
    INDEX idx_owner (OwnerID),
    INDEX idx_type (VehicleType)
);

-- ======================================================
-- TABLE 3: PARKING_SLOT
-- ======================================================
CREATE TABLE Parking_Slot (
    SlotID INT PRIMARY KEY AUTO_INCREMENT,
    SlotNo VARCHAR(10) UNIQUE NOT NULL,
    SlotType VARCHAR(30) CHECK (SlotType IN ('Compact', 'Large', 'EV', 'Handicapped')),
    Floor INT DEFAULT 1,
    Zone VARCHAR(10) DEFAULT 'A',
    Status VARCHAR(15) CHECK (Status IN ('Available', 'Occupied', 'Maintenance')) DEFAULT 'Available',
    PricePerHour DECIMAL(10,2) DEFAULT 50.00,
    INDEX idx_status (Status),
    INDEX idx_floor_zone (Floor, Zone)
);

-- ======================================================
-- TABLE 4: PARKING_RECORD
-- ======================================================
CREATE TABLE Parking_Record (
    RecordID INT PRIMARY KEY AUTO_INCREMENT,
    CarID INT,
    SlotID INT,
    CheckInTime DATETIME NOT NULL,
    CheckOutTime DATETIME,
    Duration TIME,
    TotalAmount DECIMAL(10,2),
    PaymentStatus VARCHAR(20) DEFAULT 'Pending' CHECK (PaymentStatus IN ('Pending', 'Paid', 'Cancelled')),
    Status VARCHAR(20) CHECK (Status IN ('Active', 'Completed')) DEFAULT 'Active',
    FOREIGN KEY (CarID) REFERENCES Car(CarID)
        ON UPDATE CASCADE
        ON DELETE CASCADE,
    FOREIGN KEY (SlotID) REFERENCES Parking_Slot(SlotID)
        ON UPDATE CASCADE
        ON DELETE CASCADE,
    INDEX idx_status (Status),
    INDEX idx_car (CarID),
    INDEX idx_checkin (CheckInTime)
);

-- ======================================================
-- TABLE 5: RESERVATION
-- ======================================================
CREATE TABLE Reservation (
    ReservationID INT PRIMARY KEY AUTO_INCREMENT,
    OwnerID INT,
    CarID INT,
    SlotID INT,
    ReservationTime DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
    StartTime DATETIME NOT NULL,
    EndTime DATETIME NOT NULL,
    Status VARCHAR(20) CHECK (Status IN ('Pending', 'Confirmed', 'Cancelled', 'Completed')) DEFAULT 'Pending',
    FOREIGN KEY (OwnerID) REFERENCES Owner(OwnerID)
        ON UPDATE CASCADE
        ON DELETE CASCADE,
    FOREIGN KEY (CarID) REFERENCES Car(CarID)
        ON UPDATE CASCADE
        ON DELETE CASCADE,
    FOREIGN KEY (SlotID) REFERENCES Parking_Slot(SlotID)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

-- ======================================================
-- TABLE 6: PAYMENT
-- ======================================================
CREATE TABLE Payment (
    PaymentID INT PRIMARY KEY AUTO_INCREMENT,
    RecordID INT,
    Amount DECIMAL(10,2) NOT NULL,
    PaymentMethod VARCHAR(30) CHECK (PaymentMethod IN ('Cash', 'Card', 'UPI', 'Wallet')),
    PaymentTime DATETIME DEFAULT CURRENT_TIMESTAMP,
    TransactionID VARCHAR(100),
    FOREIGN KEY (RecordID) REFERENCES Parking_Record(RecordID)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

-- ======================================================
-- TABLE 7: NOTIFICATION
-- ======================================================
CREATE TABLE Notification (
    NotificationID INT PRIMARY KEY AUTO_INCREMENT,
    OwnerID INT,
    Message TEXT NOT NULL,
    Type VARCHAR(20) CHECK (Type IN ('Info', 'Warning', 'Alert', 'Success')),
    IsRead BOOLEAN DEFAULT FALSE,
    CreatedAt DATETIME DEFAULT CURRENT_TIMESTAMP,
    FOREIGN KEY (OwnerID) REFERENCES Owner(OwnerID)
        ON UPDATE CASCADE
        ON DELETE CASCADE
);

-- ======================================================
-- SAMPLE DATA INSERTION
-- ======================================================

-- Insert Default Guest Owner
INSERT INTO Owner (Name, ContactNo, Email, Identity, MembershipType, IsGuest) VALUES
('Guest User', '0000000000', 'guest@parking.com', 'GUEST-DEFAULT', 'Guest', TRUE);

-- Insert 20 Owners
INSERT INTO Owner (Name, ContactNo, Email, Identity, Address, MembershipType) VALUES
('Rajesh Kumar', '9876543210', 'rajesh.k@email.com', 'AADHAR-1234', '123 MG Road, Bangalore', 'Premium'),
('Priya Sharma', '9876543211', 'priya.s@email.com', 'AADHAR-1235', '45 Brigade Road, Bangalore', 'VIP'),
('Amit Patel', '9876543212', 'amit.p@email.com', 'AADHAR-1236', '67 Indiranagar, Bangalore', 'Regular'),
('Sneha Reddy', '9876543213', 'sneha.r@email.com', 'AADHAR-1237', '89 Koramangala, Bangalore', 'Premium'),
('Vikram Singh', '9876543214', 'vikram.s@email.com', 'AADHAR-1238', '12 Whitefield, Bangalore', 'Regular'),
('Ananya Iyer', '9876543215', 'ananya.i@email.com', 'AADHAR-1239', '34 Jayanagar, Bangalore', 'VIP'),
('Karthik Rao', '9876543216', 'karthik.r@email.com', 'AADHAR-1240', '56 BTM Layout, Bangalore', 'Regular'),
('Divya Menon', '9876543217', 'divya.m@email.com', 'AADHAR-1241', '78 HSR Layout, Bangalore', 'Premium'),
('Rohan Gupta', '9876543218', 'rohan.g@email.com', 'AADHAR-1242', '90 Electronic City, Bangalore', 'Regular'),
('Meera Nair', '9876543219', 'meera.n@email.com', 'AADHAR-1243', '11 Malleshwaram, Bangalore', 'VIP'),
('Arjun Desai', '9876543220', 'arjun.d@email.com', 'AADHAR-1244', '22 Rajajinagar, Bangalore', 'Regular'),
('Pooja Joshi', '9876543221', 'pooja.j@email.com', 'AADHAR-1245', '33 Yelahanka, Bangalore', 'Premium'),
('Sanjay Verma', '9876543222', 'sanjay.v@email.com', 'AADHAR-1246', '44 Marathahalli, Bangalore', 'Regular'),
('Kavya Krishnan', '9876543223', 'kavya.k@email.com', 'AADHAR-1247', '55 Banashankari, Bangalore', 'VIP'),
('Nikhil Chopra', '9876543224', 'nikhil.c@email.com', 'AADHAR-1248', '66 Basavanagudi, Bangalore', 'Regular'),
('Riya Agarwal', '9876543225', 'riya.a@email.com', 'AADHAR-1249', '77 JP Nagar, Bangalore', 'Premium'),
('Aditya Saxena', '9876543226', 'aditya.s@email.com', 'AADHAR-1250', '88 Sarjapur Road, Bangalore', 'Regular'),
('Ishita Malhotra', '9876543227', 'ishita.m@email.com', 'AADHAR-1251', '99 RT Nagar, Bangalore', 'VIP'),
('Varun Kapoor', '9876543228', 'varun.k@email.com', 'AADHAR-1252', '10 Hebbal, Bangalore', 'Premium'),
('Tanvi Shah', '9876543229', 'tanvi.s@email.com', 'AADHAR-1253', '21 Nagarbhavi, Bangalore', 'Regular');

-- Insert 30 Cars
INSERT INTO Car (NumberPlate, Brand, Model, Colour, VehicleType, OwnerID) VALUES
('KA01AB1234', 'Maruti', 'Swift', 'Red', 'Hatchback', 2),
('KA02CD5678', 'Hyundai', 'Creta', 'White', 'SUV', 3),
('KA03EF9012', 'Honda', 'City', 'Black', 'Sedan', 4),
('KA04GH3456', 'Tata', 'Nexon EV', 'Blue', 'EV', 5),
('KA05IJ7890', 'Mahindra', 'XUV700', 'Silver', 'SUV', 6),
('KA06KL1234', 'Toyota', 'Fortuner', 'Grey', 'SUV', 7),
('KA07MN5678', 'Maruti', 'Baleno', 'Orange', 'Hatchback', 8),
('KA08OP9012', 'Hyundai', 'i20', 'Green', 'Hatchback', 9),
('KA09QR3456', 'Honda', 'Amaze', 'Yellow', 'Sedan', 10),
('KA10ST7890', 'Tata', 'Harrier', 'Brown', 'SUV', 11),
('KA11UV1234', 'Ford', 'EcoSport', 'Purple', 'SUV', 12),
('KA12WX5678', 'Volkswagen', 'Polo', 'Pink', 'Hatchback', 13),
('KA13YZ9012', 'Skoda', 'Rapid', 'Beige', 'Sedan', 14),
('KA14AB3456', 'Renault', 'Duster', 'Maroon', 'SUV', 15),
('KA15CD7890', 'Nissan', 'Magnite', 'Navy', 'SUV', 16),
('KA16EF1234', 'Kia', 'Seltos', 'Cream', 'SUV', 17),
('KA17GH5678', 'MG', 'Hector', 'Gold', 'SUV', 18),
('KA18IJ9012', 'Jeep', 'Compass', 'Olive', 'SUV', 19),
('KA19KL3456', 'Tesla', 'Model 3', 'White', 'EV', 20),
('KA20MN7890', 'BMW', 'X1', 'Black', 'SUV', 21),
('KA21OP1234', 'Maruti', 'Dzire', 'Red', 'Sedan', 2),
('KA22QR5678', 'Hyundai', 'Venue', 'Blue', 'SUV', 3),
('KA23ST9012', 'Honda', 'Jazz', 'White', 'Hatchback', 4),
('KA24UV3456', 'Tata', 'Tiago EV', 'Silver', 'EV', 5),
('KA25WX7890', 'Mahindra', 'Scorpio', 'Black', 'SUV', 6),
('KA26YZ1234', 'Toyota', 'Innova', 'Grey', 'SUV', 7),
('KA27AB5678', 'Maruti', 'Ertiga', 'Green', 'SUV', 8),
('KA28CD9012', 'Hyundai', 'Verna', 'Yellow', 'Sedan', 9),
('KA29EF3456', 'Honda', 'WR-V', 'Orange', 'SUV', 10),
('KA30GH7890', 'Tata', 'Safari', 'Brown', 'SUV', 11);

-- Insert 50 Parking Slots (Multiple Floors and Zones)
INSERT INTO Parking_Slot (SlotNo, SlotType, Floor, Zone, Status, PricePerHour) VALUES
-- Floor 1 - Zone A
('1A01', 'Compact', 1, 'A', 'Available', 50.00),
('1A02', 'Compact', 1, 'A', 'Available', 50.00),
('1A03', 'Large', 1, 'A', 'Available', 75.00),
('1A04', 'EV', 1, 'A', 'Available', 100.00),
('1A05', 'Handicapped', 1, 'A', 'Available', 40.00),
('1A06', 'Compact', 1, 'A', 'Available', 50.00),
('1A07', 'Large', 1, 'A', 'Available', 75.00),
('1A08', 'Compact', 1, 'A', 'Available', 50.00),
('1A09', 'EV', 1, 'A', 'Available', 100.00),
('1A10', 'Compact', 1, 'A', 'Available', 50.00),
-- Floor 1 - Zone B
('1B01', 'Compact', 1, 'B', 'Available', 50.00),
('1B02', 'Large', 1, 'B', 'Available', 75.00),
('1B03', 'Compact', 1, 'B', 'Available', 50.00),
('1B04', 'Compact', 1, 'B', 'Available', 50.00),
('1B05', 'EV', 1, 'B', 'Available', 100.00),
('1B06', 'Large', 1, 'B', 'Available', 75.00),
('1B07', 'Compact', 1, 'B', 'Available', 50.00),
('1B08', 'Handicapped', 1, 'B', 'Available', 40.00),
('1B09', 'Compact', 1, 'B', 'Available', 50.00),
('1B10', 'Large', 1, 'B', 'Available', 75.00),
-- Floor 2 - Zone A
('2A01', 'Compact', 2, 'A', 'Available', 45.00),
('2A02', 'Compact', 2, 'A', 'Available', 45.00),
('2A03', 'Large', 2, 'A', 'Available', 70.00),
('2A04', 'EV', 2, 'A', 'Available', 95.00),
('2A05', 'Compact', 2, 'A', 'Available', 45.00),
('2A06', 'Compact', 2, 'A', 'Available', 45.00),
('2A07', 'Large', 2, 'A', 'Available', 70.00),
('2A08', 'Compact', 2, 'A', 'Available', 45.00),
('2A09', 'EV', 2, 'A', 'Available', 95.00),
('2A10', 'Handicapped', 2, 'A', 'Available', 35.00),
-- Floor 2 - Zone B
('2B01', 'Compact', 2, 'B', 'Available', 45.00),
('2B02', 'Large', 2, 'B', 'Available', 70.00),
('2B03', 'Compact', 2, 'B', 'Available', 45.00),
('2B04', 'Compact', 2, 'B', 'Available', 45.00),
('2B05', 'EV', 2, 'B', 'Available', 95.00),
('2B06', 'Large', 2, 'B', 'Available', 70.00),
('2B07', 'Compact', 2, 'B', 'Available', 45.00),
('2B08', 'Compact', 2, 'B', 'Available', 45.00),
('2B09', 'Compact', 2, 'B', 'Available', 45.00),
('2B10', 'Large', 2, 'B', 'Available', 70.00),
-- Floor 3 - Zone A
('3A01', 'Compact', 3, 'A', 'Available', 40.00),
('3A02', 'Compact', 3, 'A', 'Available', 40.00),
('3A03', 'Large', 3, 'A', 'Available', 65.00),
('3A04', 'Compact', 3, 'A', 'Available', 40.00),
('3A05', 'Compact', 3, 'A', 'Available', 40.00),
('3A06', 'Large', 3, 'A', 'Available', 65.00),
('3A07', 'Compact', 3, 'A', 'Available', 40.00),
('3A08', 'Compact', 3, 'A', 'Available', 40.00),
('3A09', 'Compact', 3, 'A', 'Available', 40.00),
('3A10', 'Large', 3, 'A', 'Available', 65.00);

-- Insert Some Historical Parking Records
INSERT INTO Parking_Record (CarID, SlotID, CheckInTime, CheckOutTime, Duration, TotalAmount, PaymentStatus, Status) VALUES
(1, 1, '2024-01-15 09:00:00', '2024-01-15 11:30:00', '02:30:00', 125.00, 'Paid', 'Completed'),
(2, 3, '2024-01-15 10:00:00', '2024-01-15 14:00:00', '04:00:00', 300.00, 'Paid', 'Completed'),
(3, 5, '2024-01-15 08:30:00', '2024-01-15 17:30:00', '09:00:00', 360.00, 'Paid', 'Completed'),
(4, 4, '2024-01-16 09:15:00', '2024-01-16 12:15:00', '03:00:00', 300.00, 'Paid', 'Completed'),
(5, 6, '2024-01-16 11:00:00', '2024-01-16 15:30:00', '04:30:00', 225.00, 'Paid', 'Completed'),
(6, 7, '2024-01-17 08:00:00', '2024-01-17 18:00:00', '10:00:00', 750.00, 'Paid', 'Completed'),
(7, 2, '2024-01-17 09:30:00', '2024-01-17 13:00:00', '03:30:00', 175.00, 'Paid', 'Completed'),
(8, 8, '2024-01-18 10:00:00', '2024-01-18 12:00:00', '02:00:00', 100.00, 'Paid', 'Completed'),
(9, 9, '2024-01-18 14:00:00', '2024-01-18 19:00:00', '05:00:00', 500.00, 'Paid', 'Completed'),
(10, 10, '2024-01-19 07:00:00', '2024-01-19 16:00:00', '09:00:00', 450.00, 'Paid', 'Completed');

-- ======================================================
-- USEFUL VIEWS
-- ======================================================

-- View: Current Parking Status
CREATE VIEW Current_Parking_Status AS
SELECT 
    pr.RecordID,
    ps.SlotNo,
    ps.SlotType,
    ps.Floor,
    ps.Zone,
    c.NumberPlate,
    c.Brand,
    c.Model,
    o.Name AS OwnerName,
    o.ContactNo,
    pr.CheckInTime,
    TIMESTAMPDIFF(HOUR, pr.CheckInTime, NOW()) AS HoursParked,
    ps.PricePerHour * TIMESTAMPDIFF(HOUR, pr.CheckInTime, NOW()) AS CurrentAmount
FROM Parking_Record pr
JOIN Parking_Slot ps ON pr.SlotID = ps.SlotID
JOIN Car c ON pr.CarID = c.CarID
JOIN Owner o ON c.OwnerID = o.OwnerID
WHERE pr.Status = 'Active';

-- View: Daily Revenue
CREATE VIEW Daily_Revenue AS
SELECT 
    DATE(CheckOutTime) AS ParkingDate,
    COUNT(*) AS TotalVehicles,
    SUM(TotalAmount) AS TotalRevenue,
    AVG(TotalAmount) AS AvgRevenue
FROM Parking_Record
WHERE Status = 'Completed' AND PaymentStatus = 'Paid'
GROUP BY DATE(CheckOutTime)
ORDER BY ParkingDate DESC;

-- ======================================================
-- STORED PROCEDURES
-- ======================================================

DELIMITER //

-- Procedure: Quick Checkout by Number Plate
CREATE PROCEDURE CheckoutByPlate(IN plate VARCHAR(20))
BEGIN
    DECLARE v_record_id INT;
    DECLARE v_slot_id INT;
    DECLARE v_checkin DATETIME;
    DECLARE v_duration TIME;
    DECLARE v_amount DECIMAL(10,2);
    
    SELECT RecordID, SlotID, CheckInTime 
    INTO v_record_id, v_slot_id, v_checkin
    FROM Parking_Record pr
    JOIN Car c ON pr.CarID = c.CarID
    WHERE c.NumberPlate = plate AND pr.Status = 'Active'
    LIMIT 1;
    
    IF v_record_id IS NOT NULL THEN
        SET v_duration = TIMEDIFF(NOW(), v_checkin);
        
        SELECT PricePerHour * CEIL(TIMESTAMPDIFF(MINUTE, v_checkin, NOW()) / 60.0)
        INTO v_amount
        FROM Parking_Slot
        WHERE SlotID = v_slot_id;
        
        UPDATE Parking_Record
        SET CheckOutTime = NOW(),
            Duration = v_duration,
            TotalAmount = v_amount,
            Status = 'Completed',
            PaymentStatus = 'Paid'
        WHERE RecordID = v_record_id;
        
        UPDATE Parking_Slot
        SET Status = 'Available'
        WHERE SlotID = v_slot_id;
        
        SELECT 'Checkout successful' AS Message, v_amount AS Amount;
    ELSE
        SELECT 'No active parking found for this plate' AS Message;
    END IF;
END //

DELIMITER ;

-- ======================================================
-- END OF SQL SCRIPT
-- ======================================================